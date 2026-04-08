"""
Pipeline — Orquestrador dos três agentes.

Fluxo por snapshot:
  1. PlanningAgent   → analisa snapshot, produz ExecutionPlan
  2. StepsAgent      → gera código a partir do plano
  3. [Docker]        → executa e valida
  4. CorrectionAgent → corrige com base no erro + histórico acumulado
  5. [Docker]        → re-executa
  6. Repete 4-5 até max_attempts ou sucesso

ErrorHistory acumula os erros de TODAS as tentativas e é passado ao
CorrectionAgent a cada rodada, garantindo aprendizado incremental.

Métricas de efetividade (compilation, execution, reproduction) são coletadas
em tempo real durante a execução.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from src.agents.correction_agent import CorrectionAgent
from src.agents.planning_agent import ExecutionPlan, PlanningAgent
from src.agents.steps_agent import StepsAgent
from src.core.diff_system import compute_similarity
from src.core.docker_runner import run_docker
from src.core.error_analysis import AttemptRecord, ErrorAnalysis, ErrorHistory
from src.core.language_router import LanguageRouter
from src.core.permissions import fix_permissions_on_host, fix_permissions_in_container
from src.core.syntax_validator import validate_and_fix, ValidationSeverity
from src.core.trajectory_saver import TrajectorySaver  # NOVO
from src.core.effectiveness import (
    collect_compilation_metrics,
    collect_execution_metrics,
    collect_reproduction_metrics,
    init_effectiveness,
)
from src.rag.domain_inference import infer_domain_from_feature  # NOVO: Phase 2
from src.utils.cucumber_parser import parse_cucumber_output, tests_passed
from src.utils.logger import log


class Pipeline:
    """
    Orquestra os três agentes para um snapshot.

    Cada instância de Pipeline é stateless para um snapshot — o ErrorHistory
    é criado fresco por chamada de `run`. O repositório pode ter um histórico
    compartilhado entre snapshots (repo_history) para memória cross-snapshot.
    """

    def __init__(
        self,
        planning_agent:    PlanningAgent,
        steps_agent:       StepsAgent,
        correction_agent:  CorrectionAgent,
        llm:               Any,  # NOVO: LLM para criar agentes especializados
        max_attempts:      int = 4,
        docker_timeout:    int = 600,
        llm_timeout:       int = 300,
        dry_run:           bool = False,
        use_diffs:         bool = True,
        use_specialized_agents: bool = True,  # NOVO: usar agentes especializados
        use_rag:           bool = False,  # NOVO: usar RAG
    ):
        self.planning_agent   = planning_agent
        self.steps_agent      = steps_agent  # Fallback para modo legado
        self.correction_agent = correction_agent
        self.llm              = llm
        self.max_attempts     = max_attempts
        self.docker_timeout   = docker_timeout
        self.llm_timeout      = llm_timeout
        self.dry_run          = dry_run
        self.use_diffs        = use_diffs
        self.use_specialized_agents = use_specialized_agents
        self.use_rag          = use_rag  # NOVO
        
        # NOVO: LanguageRouter para agentes especializados
        self.language_router = LanguageRouter()

        # Memória cross-snapshot por repositório
        self._repo_histories: dict[str, ErrorHistory] = {}
        
        # Métricas de uso de diffs vs regeneração completa
        self.diff_stats = {
            "diff_attempts": 0,
            "diff_successes": 0,
            "diff_failures": 0,
            "fallback_to_full": 0,
            "diff_skipped": 0,
        }
        
        # NOVO: Salvar trajetórias completas
        self.trajectory_saver = TrajectorySaver()
        
        # NOVO: Armazena info do modelo atual para salvar trajetórias
        self.current_model_name: Optional[str] = None
        
        # NOVO: RAG Manager (lazy initialization)
        self._rag_manager = None
        if self.use_rag:
            try:
                from src.rag.rag_manager import RAGManager
                self._rag_manager = RAGManager(enabled=True)
                self._rag_manager.initialize()
            except Exception as e:
                log.warning(f"⚠️  Falha ao inicializar RAG: {e}")
                log.warning(f"   Continuando sem RAG...")
                self.use_rag = False

        # Memória cross-snapshot por repositório
        self._repo_histories: dict[str, ErrorHistory] = {}
        
        # Métricas de uso de diffs vs regeneração completa
        self.diff_stats = {
            "diff_attempts": 0,
            "diff_successes": 0,
            "diff_failures": 0,
            "fallback_to_full": 0,
            "diff_skipped": 0,
        }
        
        # NOVO: Salvar trajetórias completas
        self.trajectory_saver = TrajectorySaver()
        
        # NOVO: Armazena info do modelo atual para salvar trajetórias
        self.current_model_name: Optional[str] = None
    
    def set_model_name(self, model_name: str) -> None:
        """Define o modelo atual sendo usado (para salvar trajetórias)."""
        self.current_model_name = model_name

    def run(self, snapshot: dict) -> dict:
        """
        Executa o pipeline completo para um snapshot.

        Returns:
            dict com campos: repository, language, success, attempts,
            attempts_log, final_code, cucumber_metrics, error, etc.
        """
        repo          = snapshot.get("repository", "unknown")
        lang          = snapshot.get("language", "?")
        snapshot_path = snapshot.get("snapshot_path", "")

        log.info(f"\n{'═'*70}")
        log.info(f"🤖  {repo}  [{lang}]")
        if self.current_model_name:
            log.info(f"    🔮 Modelo: {self.current_model_name}")
        log.info(f"    📁 {snapshot_path}")
        log.info(f"    🎯 Cenário: {snapshot.get('scenario_name', '?')}")
        log.info(f"    🔁 Máx. tentativas: {self.max_attempts}")
        if self.current_model_name:
            safe_model_name = self.current_model_name.replace(':', '_')
            log.info(f"    💾 Trajetória: output/trajectories/{safe_model_name}/{repo.replace('/', '_')}/")
        log.info(f"{'═'*70}")

        result: dict = {
            "repository":       repo,
            "language":         lang,
            "snapshot_path":    snapshot_path,
            "scenario_name":    snapshot.get("scenario_name"),
            "success":          False,
            "attempts":         0,
            "attempts_log":     [],
            "final_code":       None,
            "cucumber_metrics": None,
            "effectiveness":    None,  # Consolidado da última tentativa
            "started_at":       datetime.now().isoformat(),
            "finished_at":      None,
            "error":            None,
        }

        # ── FASE 1: Planning ──────────────────────────────────────────────
        try:
            plan = self.planning_agent.plan(snapshot)
        except Exception as e:
            log.error(f"  ❌ PlanningAgent falhou: {e}")
            result["error"]       = f"PlanningAgent falhou: {e}"
            result["finished_at"] = datetime.now().isoformat()
            return result

        result["target_file"] = plan.target_file
        log.info(f"    💾 Arquivo alvo: {plan.target_file}")
        
        # ── NOVO: Domain Inference (Phase 2) ──────────────────────────────
        # Infere o domain da feature para filtrar RAG por contexto relevante
        feature_domain = "general"  # default
        if self.use_rag:
            try:
                feature_domain = infer_domain_from_feature(plan.feature_content)
                log.info(f"    🏷️  Domain detectado: {feature_domain}")
            except Exception as e:
                log.warning(f"    ⚠️  Domain inference falhou, usando 'general': {e}")
        
        result["feature_domain"] = feature_domain  # Para análise posterior

        # Histórico de erros desta execução (fresco por snapshot)
        local_history = ErrorHistory()

        # Histórico cross-snapshot do repositório (memória persistente entre snapshots)
        repo_history = self._repo_histories.setdefault(repo, ErrorHistory())

        # Histórico efetivo que o CorrectionAgent vê = local + repo cross-snapshot
        # (na primeira tentativa usamos apenas repo_history como hints para o StepsAgent)

        current_code: Optional[str] = None
        error_log:    Optional[str] = None
        last_error_category: Optional[str] = None
        consecutive_same_error: int = 0
        
        # Métricas de efetividade da última tentativa bem-sucedida
        final_effectiveness: Optional[dict] = None
        
        # Extrai código original para métricas de reprodução (se disponível)
        original_code = self._extract_original_code(snapshot)

        for attempt in range(1, self.max_attempts + 1):
            result["attempts"] = attempt
            attempt_start      = datetime.now()
            phase              = "geração" if attempt == 1 else "correção"

            # Detecção de ciclo: mesmo erro 2x consecutivas → força regeneração
            force_regen = (attempt > 1 and consecutive_same_error >= 2)
            if force_regen:
                log.warning(f"\n  ⚠️  Ciclo detectado — mesmo erro por {consecutive_same_error} tentativas. Forçando regeneração.")
                consecutive_same_error = 0
                phase = "regeneração"

            log.info(f"\n  ┌─ Tentativa {attempt}/{self.max_attempts} [{phase}] {'─'*40}")

            # ── FASE 2 ou 4: Geração / Correção ───────────────────────────
            try:
                if attempt == 1 or force_regen:
                    # Primeira tentativa (ou ciclo detectado): Agente gera do zero
                    merged_history = self._merge_histories(repo_history, local_history)
                    
                    # NOVO: Obter contexto RAG se habilitado (COM domain filtering - Phase 2)
                    rag_context = None
                    if self.use_rag and self._rag_manager:
                        try:
                            rag_context = self._rag_manager.get_context_for_step_generation(
                                feature_content=plan.feature_content,
                                steps_to_implement=plan.steps_to_implement,
                                language=plan.language,
                                top_k=3,
                                domain=feature_domain,  # NOVO: Phase 2 - domain filtering
                            )
                            if rag_context:
                                log.info(f"    📚 RAG: {len(rag_context)} chars (domain={feature_domain})")
                        except Exception as e:
                            log.warning(f"    ⚠️  RAG falhou: {e}")
                    
                    # NOVO: Usar agente especializado se habilitado
                    if self.use_specialized_agents:
                        try:
                            specialized_agent = self.language_router.route(plan, self.llm)
                            log.info(f"    🎯 Usando agente especializado: {specialized_agent.__class__.__name__}")
                            current_code = specialized_agent.generate(plan, rag_context=rag_context)
                        except Exception as e:
                            import traceback
                            log.warning(f"    ⚠️  Agente especializado falhou: {e}")
                            log.debug(f"    📋 Traceback completo:\n{traceback.format_exc()}")
                            log.info(f"    🔄 Fallback para StepsAgent genérico")
                            current_code = self.steps_agent.generate(
                                plan,
                                error_history=merged_history if merged_history.attempt_count > 0 else (
                                    repo_history if repo_history.attempt_count > 0 else None
                                ),
                            )
                    else:
                        # Modo legado: StepsAgent genérico
                        current_code = self.steps_agent.generate(
                            plan,
                            error_history=merged_history if merged_history.attempt_count > 0 else (
                                repo_history if repo_history.attempt_count > 0 else None
                            ),
                        )
                else:
                    # Tentativas seguintes: NOVO FLUXO com diffs
                    merged_history = self._merge_histories(repo_history, local_history)
                    
                    # NOVO: Obter contexto RAG para correção se habilitado
                    rag_context = None
                    if self.use_rag and self._rag_manager and error_log:
                        try:
                            rag_context = self._rag_manager.get_context_for_correction(
                                error_log=error_log,
                                current_code=current_code or "",
                                language=plan.language,
                                top_k=2
                            )
                            if rag_context:
                                log.info(f"    📚 RAG: {len(rag_context)} chars de exemplos de correção")
                        except Exception as e:
                            log.warning(f"    ⚠️  RAG correção falhou: {e}")
                    
                    # Tenta usar diffs (modo otimizado)
                    error_category = (ErrorAnalysis(error_log or "").primary_category or "").lower()
                    should_try_diffs = self._should_try_diffs_for_category(error_category)

                    if self.use_diffs and should_try_diffs:
                        try:
                            log.info("  🎯 Tentando correção com diffs (modo otimizado)...")
                            self.diff_stats["diff_attempts"] += 1
                            
                            # Gera diffs
                            diffs = self.correction_agent.analyze_and_diff(
                                plan=plan,
                                current_code=current_code or "",
                                error_log=error_log or "",
                                error_history=merged_history,
                                rag_context=rag_context,
                            )
                            
                            # Aplica diffs
                            current_code = self.steps_agent.apply_correction(
                                plan=plan,
                                current_code=current_code or "",
                                diffs=diffs,
                                strict=False,  # Non-strict: aplica o que conseguir
                            )
                            
                            self.diff_stats["diff_successes"] += 1
                            log.info("  ✅ Correção com diffs aplicada com sucesso")
                            
                        except Exception as e:
                            # Fallback: usa método completo (legado)
                            log.warning(f"  ⚠️  Diffs falharam ({e}), usando regeneração completa...")
                            self.diff_stats["diff_failures"] += 1
                            self.diff_stats["fallback_to_full"] += 1
                            
                            current_code = self.correction_agent.correct(
                                plan=plan,
                                current_code=current_code or "",
                                error_log=error_log or "",
                                error_history=merged_history,
                                rag_context=rag_context,
                            )
                    elif self.use_diffs and not should_try_diffs:
                        # pending_step/undefined_step tendem a exigir blocos maiores e quebram JSON de diffs.
                        # Para esses casos, vai direto para correção completa.
                        category_label = error_category or "desconhecida"
                        log.info(
                            f"  ↪️  Pulando modo diff para categoria '{category_label}' "
                            f"(usando regeneração completa mais confiável)"
                        )
                        self.diff_stats["diff_skipped"] += 1
                        self.diff_stats["fallback_to_full"] += 1
                        current_code = self.correction_agent.correct(
                            plan=plan,
                            current_code=current_code or "",
                            error_log=error_log or "",
                            error_history=merged_history,
                            rag_context=rag_context,
                        )
                    else:
                        # Modo legado (diffs desabilitados)
                        current_code = self.correction_agent.correct(
                            plan=plan,
                            current_code=current_code or "",
                            error_log=error_log or "",
                            error_history=merged_history,
                            rag_context=rag_context,
                        )
            except Exception as e:
                elapsed = (datetime.now() - attempt_start).seconds
                log.error(f"  │  ❌ Agente falhou ({elapsed}s): {e}")
                result["attempts_log"].append({
                    "attempt": attempt, "phase": phase,
                    "error": str(e), "elapsed_s": elapsed,
                })
                log.info(f"  └{'─'*60}")
                continue

            # ── Persiste o código no disco ─────────────────────────────────
            try:
                Path(plan.target_file).parent.mkdir(parents=True, exist_ok=True)
                Path(plan.target_file).write_text(current_code, encoding="utf-8")
                log.info(f"  │  💾 Arquivo salvo: {plan.target_file}")
                
                # NOVO: Salva trajetória completa
                if self.current_model_name:
                    file_ext = Path(plan.target_file).suffix
                    self.trajectory_saver.save_attempt(
                        model_name=self.current_model_name,
                        repository=repo,
                        scenario_name=snapshot.get("scenario_name", "unknown"),
                        language=lang,
                        attempt=attempt,
                        phase=phase,
                        code=current_code,
                        file_extension=file_ext,
                        metadata={
                            "target_file": plan.target_file,
                            "timestamp": datetime.now().isoformat(),
                            "code_lines": len(current_code.splitlines()),
                            "code_chars": len(current_code),
                        }
                    )
            except Exception as e:
                log.error(f"  │  ❌ Erro ao salvar: {e}")
                result["attempts_log"].append({
                    "attempt": attempt, "phase": phase, "error": str(e),
                })
                log.info(f"  └{'─'*60}")
                continue
            
            # ── Validação e Correção de Sintaxe PRÉ-EXECUÇÃO ───────────────
            log.info(f"  │  🔍 Validando sintaxe...")
            
            # Tenta validar e corrigir automaticamente
            fixed_code, was_fixed, corrections, remaining_issues = validate_and_fix(
                current_code, language=lang
            )
            
            # Se corrigiu algo, atualizar código
            if was_fixed:
                log.info(f"  │  🔧 Correções automáticas aplicadas:")
                for corr in corrections[:3]:  # Mostrar até 3 correções
                    log.info(f"  │     • {corr}")
                current_code = fixed_code
                
                # Salvar código corrigido
                Path(plan.target_file).write_text(current_code, encoding="utf-8")
                log.info(f"  │  💾 Código corrigido salvo")
            
            # Verificar se ainda há erros fatais
            fatal_errors = [i for i in remaining_issues if i.severity == ValidationSeverity.ERROR]
            warnings = [i for i in remaining_issues if i.severity == ValidationSeverity.WARNING]
            
            if fatal_errors:
                log.warning(f"  │  ⚠️  {len(fatal_errors)} erro(s) NÃO corrigíveis detectado(s):")
                for issue in fatal_errors[:3]:  # Mostrar até 3 erros
                    log.warning(f"  │     {issue}")
                
                # Criar log de erro sintético para o ErrorAnalysis
                syntax_error_log = "\n".join([
                    "=== ERROS DE SINTAXE NÃO CORRIGÍVEIS (pré-execução) ===",
                    *[str(issue) for issue in fatal_errors],
                    "",
                    "⚠️ Docker não será executado — código tem erros sintáticos graves.",
                ])
                
                # Adicionar ao histórico como tentativa falhada
                error_analysis = ErrorAnalysis(syntax_error_log)
                record = AttemptRecord(
                    attempt=attempt,
                    phase="validation",  # Falhou na validação de sintaxe
                    code=current_code,
                    error_log=syntax_error_log,
                    analysis=error_analysis,
                )
                local_history.add(record)
                
                # NOVO: Salva error log
                if self.current_model_name:
                    self.trajectory_saver.save_error_log(
                        model_name=self.current_model_name,
                        repository=repo,
                        scenario_name=snapshot.get("scenario_name", "unknown"),
                        attempt=attempt,
                        error_log=syntax_error_log,
                    )
                
                result["attempts_log"].append({
                    "attempt": attempt,
                    "phase": phase,
                    "syntax_errors": len(fatal_errors),
                    "auto_fixes_applied": len(corrections),
                    "skipped_docker": True,
                    "error": "Validação de sintaxe falhou (não corrigível)",
                })
                
                log.info(f"  │  ⏭️  Pulando Docker — prosseguindo para correção...")
                log.info(f"  └{'─'*60}")
                
                # Marcar error_log para próxima tentativa
                error_log = syntax_error_log
                last_error_category = "syntax_error"
                consecutive_same_error = 0  # Resetar pois é novo tipo de erro
                continue  # Pula Docker e vai para correção
            
            if warnings:
                log.info(f"  │  ⚠️  {len(warnings)} aviso(s) de sintaxe (não-fatal):")
                for issue in warnings[:2]:
                    log.info(f"  │     {issue}")
            else:
                log.info(f"  │  ✓ Validação: OK{' (após correções)' if was_fixed else ''}")
            
            # ── Coleta métricas de compilação (tempo real) ─────────────────
            compilation_metrics = collect_compilation_metrics(current_code, lang)
            compilation_ok = compilation_metrics.get("compilation", False)
            log.info(f"  │  ✓ Compilação: {'✓' if compilation_ok else '✗'}")

            # ── Dry-run: pula Docker ───────────────────────────────────────
            if self.dry_run:
                result["success"]    = True
                result["final_code"] = current_code
                log.info(f"  │  🔬 Dry-run: execução Docker ignorada.")
                log.info(f"  └{'─'*60}")
                break

            # ── FASE 3: Permissões + Docker ────────────────────────────────
            # Stage 1: Corrige permissões no host ANTES do Docker
            log.info(f"  │  🔧 Corrigindo permissões no host...")
            fix_permissions_on_host(snapshot_path)
            
            log.info(f"  │  🐳 Executando Docker ({len(plan.docker_commands)} cmd)...")
            docker_result = run_docker(
                plan.docker_commands, cwd=snapshot_path, timeout=self.docker_timeout
            )
            
            # Stage 2: Corrige permissões dentro dos containers (se necessário)
            # Nota: Isso geralmente não é necessário se Stage 1 funcionou,
            # mas mantemos disponível para casos edge
            # fix_permissions_in_container(snapshot_path)
            
            error_log = docker_result["full_log"]
            passed    = tests_passed(docker_result)
            metrics   = parse_cucumber_output(error_log)
            elapsed   = (datetime.now() - attempt_start).seconds
            
            # ── Coleta métricas de execução (tempo real) ───────────────────
            execution_metrics = collect_execution_metrics(metrics, passed)
            
            # ── Coleta métricas de reprodução (tempo real, se baseline disponível)
            reproduction_metrics = {}
            if original_code:
                reproduction_metrics = collect_reproduction_metrics(
                    generated_code=current_code,
                    original_code=original_code,
                    language=lang
                )
            
            # ── Consolida effectiveness desta tentativa ────────────────────
            attempt_effectiveness = init_effectiveness()
            attempt_effectiveness.update(compilation_metrics)
            attempt_effectiveness.update(execution_metrics)
            if reproduction_metrics:
                attempt_effectiveness.update(reproduction_metrics)
            
            # Output do container
            log.info(f"  │")
            log.info(f"  │  📋 OUTPUT DO CONTAINER")
            log.info(f"  │  {'─'*50}")
            for line in error_log.splitlines():
                log.info(f"  │  {line}")
            log.info(f"  │  {'─'*50}")

            # Análise do erro
            analysis = ErrorAnalysis(error_log)
            if not passed and analysis.categories:
                log.info(f"  │")
                log.info(f"  │  🔎 Análise: categoria={analysis.primary_category or '?'}")
                if analysis.missing_modules:
                    log.info(f"  │    Módulos inválidos: {analysis.missing_modules}")
                for hint in analysis.hints[:3]:
                    log.info(f"  │    💡 {hint}")

            # Métricas Cucumber
            self._log_metrics(metrics)
            log.info(
                f"  │  rc={docker_result['returncode']} | elapsed={elapsed}s | "
                + ("✅ PASSOU" if passed else "❌ FALHOU")
            )
            log.info(f"  └{'─'*60}")

            # Registra no histórico local e cross-repo
            record = AttemptRecord(
                attempt=attempt,
                phase=phase,
                code=current_code,
                error_log=error_log,
                analysis=analysis,
                elapsed_s=elapsed,
            )
            if not passed:
                local_history.add(record)
                repo_history.add(record)
                # Rastreia ciclo de erro repetido
                current_category = analysis.primary_category
                if current_category and current_category == last_error_category:
                    consecutive_same_error += 1
                else:
                    consecutive_same_error = 1
                    last_error_category = current_category
            else:
                consecutive_same_error = 0

            result["attempts_log"].append({
                "attempt":          attempt,
                "phase":            phase,
                "returncode":       docker_result["returncode"],
                "passed":           passed,
                "elapsed_s":        elapsed,
                "cucumber_metrics": metrics,
                "effectiveness":    attempt_effectiveness,  # NOVO: métricas em tempo real
                "error_analysis": {
                    "primary_category": analysis.primary_category,
                    "missing_modules":  analysis.missing_modules,
                    "hints":            analysis.hints[:5],
                } if not passed else None,
                "log_tail": error_log[-2000:],
            })

            if passed:
                result["success"]          = True
                result["final_code"]       = current_code
                result["cucumber_metrics"] = metrics
                result["effectiveness"]    = attempt_effectiveness  # NOVO: effectiveness consolidado
                final_effectiveness = attempt_effectiveness
                log.info(f"\n  ✅ {repo} passou na tentativa {attempt}/{self.max_attempts}  ({elapsed}s)")
                break
            else:
                if attempt < self.max_attempts:
                    log.warning(f"\n  ⚠️  Falhou — preparando correção para tentativa {attempt + 1}...")
                else:
                    log.error(f"\n  ❌ Todas as {self.max_attempts} tentativas esgotadas.")

        result["finished_at"] = datetime.now().isoformat()
        if not result["success"]:
            result["error"] = result.get("error") or "Máximo de tentativas atingido sem sucesso."
            # Se não passou, usa effectiveness da última tentativa
            if result["attempts_log"]:
                result["effectiveness"] = result["attempts_log"][-1].get("effectiveness")
        
        # Adiciona métricas de uso de diffs
        if self.use_diffs and (
            self.diff_stats["diff_attempts"] > 0 or self.diff_stats["diff_skipped"] > 0
        ):
            result["diff_stats"] = self.diff_stats.copy()
            log.info(f"\n  📊 Estatísticas de Diffs:")
            log.info(f"    Tentativas: {self.diff_stats['diff_attempts']}")
            log.info(f"    Sucessos: {self.diff_stats['diff_successes']}")
            log.info(f"    Falhas: {self.diff_stats['diff_failures']}")
            log.info(f"    Pulados: {self.diff_stats['diff_skipped']}")
            log.info(f"    Fallbacks: {self.diff_stats['fallback_to_full']}")
            if self.diff_stats['diff_attempts'] > 0:
                success_rate = (self.diff_stats['diff_successes'] / self.diff_stats['diff_attempts']) * 100
                log.info(f"    Taxa de sucesso: {success_rate:.1f}%")
        
        # NOVO: Salva metadata final da trajetória
        if self.current_model_name:
            self.trajectory_saver.save_final_result(
                model_name=self.current_model_name,
                repository=repo,
                scenario_name=snapshot.get("scenario_name", "unknown"),
                result=result,
            )

        return result

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _should_try_diffs_for_category(category: str) -> bool:
        """Decide se o modo diff é apropriado para a categoria de erro."""
        cat = (category or "").strip().lower()
        if cat in {"pending_step", "undefined_step"}:
            return False
        return True

    def _extract_original_code(self, snapshot: dict) -> Optional[str]:
        """
        Extrai código original dos step definitions para comparação.
        
        Retorna None se não disponível.
        """
        step_definitions_files = snapshot.get("step_definitions_files", [])
        
        if not step_definitions_files:
            # Tenta formato legado
            step_def_file = snapshot.get("step_definitions_file")
            if step_def_file:
                step_definitions_files = [step_def_file]
        
        if not step_definitions_files:
            return None
        
        # Concatena todos os arquivos
        original_code = "\n".join(
            sf.get("content", "") for sf in step_definitions_files
            if isinstance(sf, dict) and sf.get("content")
        )
        
        return original_code.strip() if original_code.strip() else None

    def _merge_histories(self, repo_history: ErrorHistory, local_history: ErrorHistory) -> ErrorHistory:
        """Cria um ErrorHistory mesclado de repo + local para contexto máximo."""
        merged = ErrorHistory()
        for rec in repo_history.records:
            merged.add(rec)
        for rec in local_history.records:
            if rec not in merged.records:
                merged.add(rec)
        return merged

    def _log_metrics(self, metrics: dict) -> None:
        if not metrics["scenarios"]:
            log.info(f"  │  ⚠️  Sem métricas Cucumber no output.")
            return
        sc = metrics["scenarios"]
        st = metrics["steps"]
        passed_sc  = sc.get("passed", 0)
        failed_sc  = sc.get("failed", 0)
        total_sc   = sc.get("total", passed_sc + failed_sc)
        undef_sc   = sc.get("undefined", 0)
        passed_st  = st.get("passed", 0)
        skipped_st = st.get("skipped", 0)
        failed_st  = st.get("failed", 0)
        undef_st   = st.get("undefined", 0)
        total_st   = st.get("total", 0)
        icon_sc    = "✅" if failed_sc == 0 and undef_sc == 0 else "❌"
        log.info(f"  │")
        log.info(
            f"  │  {icon_sc} Scenarios : {passed_sc}/{total_sc} passed"
            + (f"  {failed_sc} failed" if failed_sc else "")
            + (f"  {undef_sc} undefined" if undef_sc else "")
        )
        log.info(
            f"  │  📋 Steps     : {passed_st}/{total_st} passed"
            + (f"  {failed_st} failed" if failed_st else "")
            + (f"  {skipped_st} skipped" if skipped_st else "")
            + (f"  {undef_st} undefined" if undef_st else "")
        )
        if metrics["duration"]:
            log.info(
                f"  │  ⏱️  Duração   : {metrics['duration']}"
                + (f" (steps: {metrics['executing_steps_duration']})"
                   if metrics["executing_steps_duration"] else "")
            )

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
from typing import Any, Literal, Optional

from src.agents.correction_agent import CorrectionAgent
from src.agents.planning_agent import ExecutionPlan, PlanningAgent
from src.agents.steps_agent import StepsAgent
from src.core.docker_runner import run_docker
from src.core.error_analysis import AttemptRecord, ErrorAnalysis, ErrorHistory
from src.core.patch_reranker import PatchCandidate, rank_patch_candidates, summarize_patch_attempts
from src.core.pre_execution_gate import run_pre_execution_gate
from src.core.language_router import LanguageRouter
from src.core.permissions import fix_permissions_on_host, fix_permissions_in_container
from src.core.trajectory_saver import TrajectorySaver  # NOVO
from src.core.effectiveness import (
    collect_execution_metrics,
    collect_reproduction_metrics,
    init_effectiveness,
)
from src.rag.domain_inference import infer_domain_from_feature  # NOVO: Phase 2
from src.utils.code_extractor import contains_generation_artifacts, sanitize_code_artifacts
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
        correction_mode: Literal["baseline_json_diff", "search_replace_first"] = "baseline_json_diff",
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
        self.correction_mode  = correction_mode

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
            "diff_no_op": 0,
        }

        self.strategy_stats = {
            "search_replace": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
            "json_diff": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
            "full_regeneration": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
        }
        
        # NOVO: Salvar trajetórias completas
        self.trajectory_saver = TrajectorySaver()
        
        # NOVO: Armazena info do modelo atual para salvar trajetórias
        self.current_model_name: Optional[str] = None
        self.current_provider: Optional[str] = None
        self.current_run_id: Optional[str] = None
        self.current_rag_mode: str = "rag_off"
        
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
    
    def set_model_name(self, model_name: str) -> None:
        """Define o modelo atual sendo usado (para salvar trajetórias)."""
        self.current_model_name = model_name

    def set_execution_context(
        self,
        model_name: str,
        provider: str,
        run_id: str,
        rag_enabled: bool,
    ) -> None:
        self.current_model_name = model_name
        self.current_provider = provider
        self.current_run_id = run_id
        self.current_rag_mode = "rag_on" if rag_enabled else "rag_off"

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
        if self.current_provider:
            log.info(f"    🏭 Provider: {self.current_provider}")
        if self.current_run_id:
            log.info(f"    🧪 Run ID: {self.current_run_id} ({self.current_rag_mode})")
        log.info(f"    📁 {snapshot_path}")
        log.info(f"    🎯 Cenário: {snapshot.get('scenario_name', '?')}")
        log.info(f"    🔁 Máx. tentativas: {self.max_attempts}")
        if self.current_model_name:
            safe_model_name = f"{self.current_model_name}_{self.current_rag_mode}".replace(':', '_')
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
            "run_id":           self.current_run_id,
            "model_name":       self.current_model_name,
            "provider":         self.current_provider,
            "rag_enabled":      self.use_rag,
            "rag_mode":         self.current_rag_mode,
            "correction_mode":  self.correction_mode,
            "all_steps_passed": False,
            "has_undefined_steps": False,
            "has_failed_steps": False,
            "scenarios_passed": 0,
            "scenarios_total": 0,
            "steps_passed": 0,
            "steps_total": 0,
            "started_at":       datetime.now().isoformat(),
            "finished_at":      None,
            "error":            None,
            "planning_agent_tools": None,
        }

        self.diff_stats = {
            "diff_attempts": 0,
            "diff_successes": 0,
            "diff_failures": 0,
            "fallback_to_full": 0,
            "diff_skipped": 0,
            "diff_no_op": 0,
        }
        self.strategy_stats = {
            "search_replace": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
            "json_diff": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
            "full_regeneration": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
        }

        # ── FASE 1: Planning ──────────────────────────────────────────────
        self._reset_agent_tool_runtime(self.planning_agent)
        try:
            plan = self.planning_agent.plan(snapshot)
        except Exception as e:
            result["planning_agent_tools"] = self._consume_agent_tool_trace(
                role="planning",
                agent=self.planning_agent,
            )
            log.error(f"  ❌ PlanningAgent falhou: {e}")
            result["error"]       = f"PlanningAgent falhou: {e}"
            result["finished_at"] = datetime.now().isoformat()
            trajectory_model = self._trajectory_model_name()
            if trajectory_model:
                self.trajectory_saver.save_final_result(
                    model_name=trajectory_model,
                    repository=repo,
                    scenario_name=snapshot.get("scenario_name", "unknown"),
                    result=result,
                )
            return result
        result["planning_agent_tools"] = self._consume_agent_tool_trace(
            role="planning",
            agent=self.planning_agent,
        )

        result["target_file"] = plan.target_file
        plan.rag_enabled = self.use_rag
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
            attempt_strategy   = "generation" if attempt == 1 else "full_regeneration"
            patch_ranking: Optional[list[dict[str, Any]]] = None
            attempt_replay: Optional[dict[str, Any]] = None
            attempt_agent_tools: list[dict[str, Any]] = []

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
                    
                    attempt_strategy = "generation" if attempt == 1 else "full_regeneration"
                    # NOVO: Usar agente especializado se habilitado
                    if self.use_specialized_agents:
                        try:
                            specialized_agent = self.language_router.route(plan, self.llm)
                            log.info(f"    🎯 Usando agente especializado: {specialized_agent.__class__.__name__}")
                            self._reset_agent_tool_runtime(specialized_agent)
                            try:
                                current_code = specialized_agent.generate(plan, rag_context=rag_context)
                            finally:
                                attempt_agent_tools.append(
                                    self._consume_agent_tool_trace(
                                        role="generation",
                                        agent=specialized_agent,
                                    )
                                )
                        except Exception as e:
                            import traceback
                            log.warning(f"    ⚠️  Agente especializado falhou: {e}")
                            log.debug(f"    📋 Traceback completo:\n{traceback.format_exc()}")
                            log.info(f"    🔄 Fallback para StepsAgent genérico")
                            self._reset_agent_tool_runtime(self.steps_agent)
                            try:
                                current_code = self.steps_agent.generate(plan, rag_context=rag_context)
                            finally:
                                attempt_agent_tools.append(
                                    self._consume_agent_tool_trace(
                                        role="generation_fallback",
                                        agent=self.steps_agent,
                                    )
                                )
                    else:
                        # Modo legado: StepsAgent genérico
                        self._reset_agent_tool_runtime(self.steps_agent)
                        try:
                            current_code = self.steps_agent.generate(plan, rag_context=rag_context)
                        finally:
                            attempt_agent_tools.append(
                                self._consume_agent_tool_trace(
                                    role="generation",
                                    agent=self.steps_agent,
                                )
                            )
                else:
                    # Tentativas seguintes: fluxo de correção com estratégia configurável
                    merged_history = self._merge_histories(repo_history, local_history)
                    attempt_strategy = "full_regeneration"
                    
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
                    
                    error_category = (ErrorAnalysis(error_log or "").primary_category or "").lower()
                    infra_only_categories = {
                        "docker_daemon_error",
                        "timeout_error",
                        "infra_timeout",
                        "connection_refused",
                        "port_in_use",
                    }
                    if error_category in infra_only_categories:
                        log.info(
                            f"  ↪️  Erro de infraestrutura '{error_category}': "
                            "reexecutando sem mutar código."
                        )
                        attempt_strategy = "retry_execution"
                        correction_applied = True
                        strategies = []
                    else:
                        correction_applied = False
                    correction_trace_active = not correction_applied
                    if correction_trace_active:
                        self._reset_agent_tool_runtime(self.correction_agent)
                    try:
                        should_try_diffs = self._should_try_diffs_for_category(error_category)
                        if not correction_applied:
                            capabilities = getattr(self.llm, "_brin_capabilities", None)
                            supports_json_mode = (
                                bool(getattr(capabilities, "supports_json_mode", False))
                                if capabilities is not None
                                else True
                            )
                            prefer_search_replace = not supports_json_mode
                            pending_like_category = error_category in {
                                "pending_step",
                                "undefined_step",
                                "undefined_steps",
                                "undefined_steps_alt",
                            }

                            strategies: list[str]
                            if self.use_diffs and should_try_diffs:
                                if pending_like_category:
                                    strategies = ["search_replace", "json_diff", "full_regeneration"]
                                elif prefer_search_replace:
                                    strategies = ["search_replace", "full_regeneration"]
                                    if self.correction_mode == "baseline_json_diff":
                                        log.info(
                                            "  ↪️  Modelo sem JSON mode: usando SEARCH/REPLACE como padrão."
                                        )
                                elif self.correction_mode == "search_replace_first":
                                    strategies = ["search_replace", "json_diff", "full_regeneration"]
                                else:
                                    strategies = ["json_diff", "full_regeneration"]
                            else:
                                if self.use_diffs and not should_try_diffs:
                                    category_label = error_category or "desconhecida"
                                    log.info(
                                        f"  ↪️  Pulando patch incremental para categoria '{category_label}' "
                                        f"(usando regeneração completa)"
                                    )
                                    self.diff_stats["diff_skipped"] += 1
                                    self.diff_stats["fallback_to_full"] += 1
                                strategies = ["full_regeneration"]

                        previous_code = current_code or ""
                        patch_candidates: list[PatchCandidate] = []

                        for strategy in strategies:
                            try:
                                if strategy == "search_replace":
                                    self.strategy_stats["search_replace"]["attempts"] += 1
                                    log.info("  🎯 Tentando correção SEARCH/REPLACE (CAT+EDIT)...")
                                    edits = self.correction_agent.analyze_and_search_replace(
                                        plan=plan,
                                        current_code=previous_code,
                                        error_log=error_log or "",
                                        error_history=merged_history,
                                        rag_context=rag_context,
                                    )
                                    patched_code, summary = self.steps_agent.apply_correction(
                                        plan=plan,
                                        current_code=previous_code,
                                        search_replace_edits=edits,
                                        strict=False,
                                        return_summary=True,
                                    )
                                    if not summary.get("code_changed"):
                                        self.strategy_stats["search_replace"]["no_op"] += 1
                                        raise ValueError("SEARCH/REPLACE aplicado sem mudança real (no-op)")
                                    self.strategy_stats["search_replace"]["applied"] += 1
                                    patch_candidates.append(
                                        PatchCandidate(
                                            strategy="search_replace",
                                            code=patched_code,
                                            metadata={"summary": summary, "edits_count": len(edits)},
                                        )
                                    )
                                    continue

                                if strategy == "json_diff":
                                    self.strategy_stats["json_diff"]["attempts"] += 1
                                    self.diff_stats["diff_attempts"] += 1
                                    log.info("  🎯 Tentando correção com JSON diffs...")
                                    diffs = self.correction_agent.analyze_and_diff(
                                        plan=plan,
                                        current_code=previous_code,
                                        error_log=error_log or "",
                                        error_history=merged_history,
                                        rag_context=rag_context,
                                    )
                                    patched_code, summary = self.steps_agent.apply_correction(
                                        plan=plan,
                                        current_code=previous_code,
                                        diffs=diffs,
                                        strict=False,
                                        return_summary=True,
                                    )
                                    if not summary.get("code_changed"):
                                        self.strategy_stats["json_diff"]["no_op"] += 1
                                        self.diff_stats["diff_no_op"] += 1
                                        raise ValueError("JSON diff aplicado sem mudança real (no-op)")
                                    self.strategy_stats["json_diff"]["applied"] += 1
                                    self.diff_stats["diff_successes"] += 1
                                    patch_candidates.append(
                                        PatchCandidate(
                                            strategy="json_diff",
                                            code=patched_code,
                                            metadata={"summary": summary, "diffs_count": len(diffs)},
                                        )
                                    )
                                    continue

                                self.strategy_stats["full_regeneration"]["attempts"] += 1
                                regenerated_code = self.correction_agent.correct(
                                    plan=plan,
                                    current_code=previous_code,
                                    error_log=error_log or "",
                                    error_history=merged_history,
                                    rag_context=rag_context,
                                )
                                if regenerated_code.strip() == previous_code.strip():
                                    self.strategy_stats["full_regeneration"]["no_op"] += 1
                                else:
                                    self.strategy_stats["full_regeneration"]["applied"] += 1
                                patch_candidates.append(
                                    PatchCandidate(
                                        strategy="full_regeneration",
                                        code=regenerated_code,
                                        metadata={"summary": {"code_changed": regenerated_code.strip() != previous_code.strip()}},
                                    )
                                )
                                continue

                            except Exception as strategy_error:
                                if strategy == "search_replace":
                                    self.strategy_stats["search_replace"]["failures"] += 1
                                    self.strategy_stats["search_replace"]["parse_failures"] += 1
                                    log.warning(f"  ⚠️  SEARCH/REPLACE falhou: {strategy_error}")
                                elif strategy == "json_diff":
                                    self.strategy_stats["json_diff"]["failures"] += 1
                                    self.strategy_stats["json_diff"]["parse_failures"] += 1
                                    self.diff_stats["diff_failures"] += 1
                                    self.diff_stats["fallback_to_full"] += 1
                                    log.warning(f"  ⚠️  JSON diff falhou: {strategy_error}")
                                else:
                                    self.strategy_stats["full_regeneration"]["failures"] += 1
                                    log.warning(f"  ⚠️  Regeneração completa falhou: {strategy_error}")
                                continue

                        if patch_candidates:
                            ranked_candidates = rank_patch_candidates(
                                base_code=previous_code,
                                candidates=patch_candidates,
                                language=lang,
                                expected_steps=plan.steps_to_implement,
                                file_extension=plan.file_extension,
                                error_log=error_log or "",
                            )
                            selected_candidate = ranked_candidates[0]
                            current_code = selected_candidate.code
                            attempt_strategy = selected_candidate.strategy
                            self.strategy_stats[attempt_strategy]["selected"] += 1
                            patch_ranking = [
                                candidate.to_dict()
                                for candidate in ranked_candidates[:3]
                            ]
                            correction_applied = True

                            log.info(
                                f"  🏁 Melhor candidato: {attempt_strategy} "
                                f"(score={selected_candidate.total_score:.2f}, "
                                f"similarity={selected_candidate.similarity:.3f})"
                            )
                            for alternative in ranked_candidates[1:3]:
                                log.info(
                                    f"     ↳ alternativa {alternative.strategy} "
                                    f"score={alternative.total_score:.2f}"
                                )

                        if not correction_applied:
                            raise ValueError("Nenhuma estratégia de correção conseguiu gerar patch válido")
                    finally:
                        if correction_trace_active:
                            attempt_agent_tools.append(
                                self._consume_agent_tool_trace(
                                    role="correction",
                                    agent=self.correction_agent,
                                )
                            )
            except Exception as e:
                elapsed = (datetime.now() - attempt_start).seconds
                log.error(f"  │  ❌ Agente falhou ({elapsed}s): {e}")
                result["attempts_log"].append({
                    "attempt": attempt, "phase": phase,
                    "error": str(e), "elapsed_s": elapsed,
                    "correction_strategy": attempt_strategy,
                    "failure_reason": "agent_error",
                    "patch_ranking": patch_ranking,
                    "agent_tools": attempt_agent_tools,
                })
                log.info(f"  └{'─'*60}")
                continue

            # ── Persiste o código no disco ─────────────────────────────────
            try:
                current_code = sanitize_code_artifacts(current_code or "")
                if not current_code.strip():
                    raise ValueError("Saída do agente vazia após sanitização")
                if contains_generation_artifacts(current_code):
                    raise ValueError("Saída do agente contém marcadores/fences inválidos")
                Path(plan.target_file).parent.mkdir(parents=True, exist_ok=True)
                Path(plan.target_file).write_text(current_code, encoding="utf-8")
                log.info(f"  │  💾 Arquivo salvo: {plan.target_file}")
                
                # NOVO: Salva trajetória completa
                trajectory_model = self._trajectory_model_name()
                if trajectory_model:
                    file_ext = Path(plan.target_file).suffix
                    attempt_path = self.trajectory_saver.save_attempt(
                        model_name=trajectory_model,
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
                            "agent_tools": attempt_agent_tools,
                            "replay": self._build_replay_manifest(
                                repository=repo,
                                language=lang,
                                scenario_name=snapshot.get("scenario_name", "unknown"),
                                snapshot_path=snapshot_path,
                                target_file=plan.target_file,
                                attempt=attempt,
                                phase=phase,
                                file_extension=file_ext,
                            ),
                        }
                    )
                    attempt_replay = self._build_replay_manifest(
                        repository=repo,
                        language=lang,
                        scenario_name=snapshot.get("scenario_name", "unknown"),
                        snapshot_path=snapshot_path,
                        target_file=plan.target_file,
                        attempt=attempt,
                        phase=phase,
                        file_extension=file_ext,
                    )
                    attempt_replay["code_path"] = str(attempt_path)
            except Exception as e:
                log.error(f"  │  ❌ Erro ao salvar: {e}")
                result["attempts_log"].append({
                    "attempt": attempt,
                    "phase": phase,
                    "error": str(e),
                    "correction_strategy": attempt_strategy,
                    "failure_reason": "write_error",
                    "replay": attempt_replay,
                    "agent_tools": attempt_agent_tools,
                })
                log.info(f"  └{'─'*60}")
                continue
            
            # ── Gate pré-execução em camadas ───────────────────────────────
            log.info(f"  │  🔍 Executando gate pré-execução...")
            gate_result = run_pre_execution_gate(
                code=current_code,
                language=lang,
                expected_steps=plan.steps_to_implement,
                file_extension=plan.file_extension,
                snapshot_path=snapshot_path,
                target_file=plan.target_file,
                scenario_name=plan.scenario_name,
                audit_context={
                    "run_id": self.current_run_id,
                    "attempt": attempt,
                    "repository": repo,
                    "scenario_name": plan.scenario_name,
                    "model_name": self.current_model_name,
                    "provider": self.current_provider,
                    "policy_scope": "pre_execution_gate",
                },
            )
            current_code = gate_result["final_code"]
            self._log_pre_execution_gate(gate_result)

            if gate_result["code_changed"]:
                Path(plan.target_file).write_text(current_code, encoding="utf-8")
                log.info(f"  │  💾 Código pós-gate salvo")

            compilation_metrics = gate_result["compilation"]
            attempt_effectiveness = init_effectiveness()
            attempt_effectiveness.update(compilation_metrics)

            if gate_result["should_skip_docker"]:
                gate_error_log = self._build_pre_execution_error_log(gate_result)
                elapsed = (datetime.now() - attempt_start).seconds
                gate_failure_reason = self._classify_pre_execution_failure_reason(
                    gate_result["primary_blocker"]
                )
                error_analysis = ErrorAnalysis(gate_error_log)
                record = AttemptRecord(
                    attempt=attempt,
                    phase="validation",
                    code=current_code,
                    error_log=gate_error_log,
                    analysis=error_analysis,
                    elapsed_s=elapsed,
                    correction_strategy=attempt_strategy,
                    failure_reason=gate_failure_reason,
                    primary_blocker=gate_result["primary_blocker"],
                )
                local_history.add(record)

                trajectory_model = self._trajectory_model_name()
                if trajectory_model:
                    error_log_path = self.trajectory_saver.save_error_log(
                        model_name=trajectory_model,
                        repository=repo,
                        scenario_name=snapshot.get("scenario_name", "unknown"),
                        attempt=attempt,
                        error_log=gate_error_log,
                    )
                    if attempt_replay is None:
                        attempt_replay = self._build_replay_manifest(
                            repository=repo,
                            language=lang,
                            scenario_name=snapshot.get("scenario_name", "unknown"),
                            snapshot_path=snapshot_path,
                            target_file=plan.target_file,
                            attempt=attempt,
                            phase=phase,
                            file_extension=Path(plan.target_file).suffix,
                        )
                    attempt_replay["error_log_path"] = str(error_log_path)

                result["attempts_log"].append({
                    "attempt": attempt,
                    "phase": phase,
                    "correction_strategy": attempt_strategy,
                    "elapsed_s": elapsed,
                    "auto_fixes_applied": len(gate_result["auto_fixes_applied"]),
                    "skipped_docker": True,
                    "error": gate_result["blocking_reasons"][0]["message"] if gate_result["blocking_reasons"] else "Gate pré-execução falhou",
                    "failure_reason": gate_failure_reason,
                    "effectiveness": attempt_effectiveness,
                    "pre_execution_gate": {
                        "primary_blocker": gate_result["primary_blocker"],
                        "stages": gate_result["stages"],
                        "blocking_reasons": gate_result["blocking_reasons"],
                    },
                    "patch_ranking": patch_ranking,
                    "agent_tools": attempt_agent_tools,
                    "replay": attempt_replay,
                    "error_analysis": {
                        "primary_category": error_analysis.primary_category,
                        "missing_modules": error_analysis.missing_modules,
                        "hints": error_analysis.hints[:5],
                    } if error_analysis.categories else None,
                    "log_tail": gate_error_log[-2000:],
                })

                log.info(f"  │  ⏭️  Pulando Docker — prosseguindo para correção...")
                log.info(f"  └{'─'*60}")

                error_log = gate_error_log
                last_error_category = gate_failure_reason
                consecutive_same_error = 0
                continue

            # ── Dry-run: pula Docker ───────────────────────────────────────
            if self.dry_run:
                result["success"]    = True
                result["final_code"] = current_code
                # Dry-run não possui execução real de steps/cenários.
                result["all_steps_passed"] = False
                result["has_undefined_steps"] = False
                result["has_failed_steps"] = False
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

            scenarios = metrics.get("scenarios", {}) if metrics else {}
            steps = metrics.get("steps", {}) if metrics else {}
            failure_reason = None if passed else self._classify_failure_reason(
                analysis, metrics, docker_result
            )

            # Registra no histórico local e cross-repo
            record = AttemptRecord(
                attempt=attempt,
                phase=phase,
                code=current_code,
                error_log=error_log,
                analysis=analysis,
                elapsed_s=elapsed,
                correction_strategy=attempt_strategy,
                failure_reason=None if passed else failure_reason,
                primary_blocker=None if passed else analysis.primary_category,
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

            if not passed:
                trajectory_model = self._trajectory_model_name()
                if trajectory_model:
                    error_log_path = self.trajectory_saver.save_error_log(
                        model_name=trajectory_model,
                        repository=repo,
                        scenario_name=snapshot.get("scenario_name", "unknown"),
                        attempt=attempt,
                        error_log=error_log,
                    )
                    if attempt_replay is None:
                        attempt_replay = self._build_replay_manifest(
                            repository=repo,
                            language=lang,
                            scenario_name=snapshot.get("scenario_name", "unknown"),
                            snapshot_path=snapshot_path,
                            target_file=plan.target_file,
                            attempt=attempt,
                            phase=phase,
                            file_extension=Path(plan.target_file).suffix,
                        )
                    attempt_replay["error_log_path"] = str(error_log_path)

            result["attempts_log"].append({
                "attempt":          attempt,
                "phase":            phase,
                "correction_strategy": attempt_strategy,
                "returncode":       docker_result["returncode"],
                "passed":           passed,
                "elapsed_s":        elapsed,
                "cucumber_metrics": metrics,
                "failure_reason":   failure_reason,
                "effectiveness":    attempt_effectiveness,  # NOVO: métricas em tempo real
                "patch_ranking":    patch_ranking,
                "agent_tools":      attempt_agent_tools,
                "replay":          attempt_replay,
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
                result["scenarios_passed"] = scenarios.get("passed", 0)
                result["scenarios_total"] = scenarios.get("total", 0)
                result["steps_passed"] = steps.get("passed", 0)
                result["steps_total"] = steps.get("total", 0)
                result["has_undefined_steps"] = (steps.get("undefined", 0) > 0) or (scenarios.get("undefined", 0) > 0)
                result["has_failed_steps"] = (steps.get("failed", 0) > 0) or (scenarios.get("failed", 0) > 0)
                result["all_steps_passed"] = (
                    result["steps_total"] > 0
                    and result["steps_passed"] == result["steps_total"]
                    and not result["has_undefined_steps"]
                    and not result["has_failed_steps"]
                )
                final_effectiveness = attempt_effectiveness
                log.info(f"\n  ✅ {repo} passou na tentativa {attempt}/{self.max_attempts}  ({elapsed}s)")
                break
            else:
                result["scenarios_passed"] = scenarios.get("passed", 0)
                result["scenarios_total"] = scenarios.get("total", 0)
                result["steps_passed"] = steps.get("passed", 0)
                result["steps_total"] = steps.get("total", 0)
                result["has_undefined_steps"] = (steps.get("undefined", 0) > 0) or (scenarios.get("undefined", 0) > 0)
                result["has_failed_steps"] = (steps.get("failed", 0) > 0) or (scenarios.get("failed", 0) > 0)
                result["all_steps_passed"] = False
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
            selected_json_diff_attempts = [
                attempt for attempt in result["attempts_log"]
                if attempt.get("correction_strategy") == "json_diff"
            ]
            selected_json_diff_gate_passes = [
                attempt for attempt in selected_json_diff_attempts
                if not attempt.get("skipped_docker")
            ]
            selected_json_diff_test_passes = [
                attempt for attempt in selected_json_diff_attempts
                if attempt.get("passed") is True
            ]
            result["diff_stats"] = self.diff_stats.copy()
            result["diff_stats"].update(
                {
                    "selected_attempts": len(selected_json_diff_attempts),
                    "selected_gate_passes": len(selected_json_diff_gate_passes),
                    "selected_test_passes": len(selected_json_diff_test_passes),
                }
            )
            log.info(f"\n  📊 Estatísticas de Diffs:")
            log.info(f"    Tentativas de geração: {self.diff_stats['diff_attempts']}")
            log.info(f"    Patches válidos/aplicados: {self.diff_stats['diff_successes']}")
            log.info(f"    Falhas de geração/aplicação: {self.diff_stats['diff_failures']}")
            log.info(f"    Pulados: {self.diff_stats['diff_skipped']}")
            log.info(f"    Fallbacks para regeneração: {self.diff_stats['fallback_to_full']}")
            if self.diff_stats['diff_attempts'] > 0:
                success_rate = (self.diff_stats['diff_successes'] / self.diff_stats['diff_attempts']) * 100
                log.info(f"    Taxa de patch válido: {success_rate:.1f}%")
            log.info(f"    Selecionado pelo reranker: {len(selected_json_diff_attempts)}")
            if selected_json_diff_attempts:
                gate_rate = (len(selected_json_diff_gate_passes) / len(selected_json_diff_attempts)) * 100
                test_rate = (len(selected_json_diff_test_passes) / len(selected_json_diff_attempts)) * 100
                log.info(f"    Aprovado no gate local: {gate_rate:.1f}%")
                log.info(f"    Passou Docker/testes: {test_rate:.1f}%")

        result["strategy_stats"] = self.strategy_stats.copy()
        patch_attempts = (
            self.strategy_stats["search_replace"]["attempts"]
            + self.strategy_stats["json_diff"]["attempts"]
        )
        patch_applied = (
            self.strategy_stats["search_replace"]["applied"]
            + self.strategy_stats["json_diff"]["applied"]
        )
        patch_no_ops = (
            self.strategy_stats["search_replace"]["no_op"]
            + self.strategy_stats["json_diff"]["no_op"]
        )
        docker_trials = [a for a in result["attempts_log"] if "returncode" in a]
        docker_passed = [a for a in docker_trials if a.get("passed")]
        syntax_trials = [a for a in result["attempts_log"] if a.get("failure_reason") != "syntax"]
        pre_execution_passed = [a for a in result["attempts_log"] if not a.get("skipped_docker")]
        result["patch_metrics"] = {
            "patch_apply_rate": (patch_applied / patch_attempts) if patch_attempts else 0.0,
            "no_op_rate": (patch_no_ops / patch_attempts) if patch_attempts else 0.0,
            "syntax_pass_rate": (len(syntax_trials) / len(result["attempts_log"])) if result["attempts_log"] else 0.0,
            "pre_execution_pass_rate": (len(pre_execution_passed) / len(result["attempts_log"])) if result["attempts_log"] else 0.0,
            "docker_pass_rate": (len(docker_passed) / len(docker_trials)) if docker_trials else 0.0,
        }
        result["patch_metrics"].update(summarize_patch_attempts(result["attempts_log"]))

        if result["patch_metrics"]["reranked_attempts"] > 0:
            log.info(f"\n  📍 Estatísticas de Reranking:")
            log.info(f"    Tentativas reranqueadas: {result['patch_metrics']['reranked_attempts']}")
            log.info(
                "    Cobertura total do candidato selecionado: "
                f"{result['patch_metrics']['selected_full_coverage_rate'] * 100:.1f}%"
            )
            log.info(
                "    Aprovado no gate local: "
                f"{result['patch_metrics']['selected_gate_pass_rate'] * 100:.1f}%"
            )
            log.info(
                "    Passou Docker/testes após seleção: "
                f"{result['patch_metrics']['selected_execution_pass_rate'] * 100:.1f}%"
            )
            if result["patch_metrics"]["line_hint_attempts"] > 0:
                log.info(
                    "    Acerto exato de linha: "
                    f"{result['patch_metrics']['selected_exact_line_hit_rate'] * 100:.1f}%"
                )
                log.info(
                    "    Acerto em raio de 10 linhas: "
                    f"{result['patch_metrics']['selected_radius_10_line_hit_rate'] * 100:.1f}%"
                )

        result["replay"] = self._build_replay_manifest(
            repository=repo,
            language=lang,
            scenario_name=snapshot.get("scenario_name", "unknown"),
            snapshot_path=snapshot_path,
            target_file=result.get("target_file"),
        )
        result["replay"]["attempts_recorded"] = len(result["attempts_log"])
        
        # NOVO: Salva metadata final da trajetória
        trajectory_model = self._trajectory_model_name()
        if trajectory_model:
            metadata_path = self.trajectory_saver.save_final_result(
                model_name=trajectory_model,
                repository=repo,
                scenario_name=snapshot.get("scenario_name", "unknown"),
                result=result,
            )
            result["replay"]["metadata_path"] = str(metadata_path)

        return result

    # ── helpers ──────────────────────────────────────────────────────────

    def _trajectory_model_name(self) -> Optional[str]:
        if not self.current_model_name:
            return None
        return f"{self.current_model_name}_{self.current_rag_mode}"

    @staticmethod
    def _reset_agent_tool_runtime(agent: Any) -> None:
        clear_fn = getattr(agent, "clear_tool_runtime_events", None)
        if callable(clear_fn):
            clear_fn()

    @staticmethod
    def _consume_agent_tool_trace(role: str, agent: Any) -> dict[str, Any]:
        summary_fn = getattr(agent, "consume_tool_runtime_summary", None)
        if callable(summary_fn):
            tool_runtime = summary_fn()
        else:
            get_fn = getattr(agent, "get_tool_runtime_summary", None)
            tool_runtime = get_fn() if callable(get_fn) else {
                "total_calls": 0,
                "successful_calls": 0,
                "failed_calls": 0,
                "avg_latency_ms": 0,
                "unique_tools": [],
                "tools_by_name": {},
                "events": [],
            }
            clear_fn = getattr(agent, "clear_tool_runtime_events", None)
            if callable(clear_fn):
                clear_fn()
        return {
            "role": role,
            "agent_name": agent.__class__.__name__,
            "tool_runtime": tool_runtime,
        }

    def _build_replay_manifest(
        self,
        *,
        repository: str,
        language: str,
        scenario_name: str | None,
        snapshot_path: str,
        target_file: str | None,
        attempt: int | None = None,
        phase: str | None = None,
        file_extension: str | None = None,
    ) -> dict[str, Any]:
        manifest = {
            "run_id": self.current_run_id,
            "model_name": self.current_model_name,
            "provider": self.current_provider,
            "rag_mode": self.current_rag_mode,
            "correction_mode": self.correction_mode,
            "repository": repository,
            "language": language,
            "scenario_name": scenario_name,
            "snapshot_path": snapshot_path,
            "target_file": target_file,
        }

        trajectory_model = self._trajectory_model_name()
        if trajectory_model:
            manifest["trajectory_model"] = trajectory_model
            manifest.update(
                self.trajectory_saver.build_replay_manifest(
                    model_name=trajectory_model,
                    repository=repository,
                    scenario_name=scenario_name or "unknown",
                    attempt=attempt,
                    phase=phase,
                    file_extension=file_extension,
                )
            )
        return manifest

    @staticmethod
    def _should_try_diffs_for_category(category: str) -> bool:
        """Decide se o modo diff é apropriado para a categoria de erro."""
        cat = (category or "").strip().lower()
        if cat in {
            "docker_daemon_error",
            "timeout_error",
            "infra_timeout",
            "connection_refused",
            "port_in_use",
        }:
            return False
        return True

    def _extract_original_code(self, snapshot: dict) -> Optional[str]:
        """
        Extrai código original dos step definitions para comparação.
        
        Retorna None se não disponível.
        """
        step_definitions_files = snapshot.get("step_definitions_files", [])
        
        if not step_definitions_files:
            snapshot_step_def = snapshot.get("snapshot_step_definition_file")
            if snapshot_step_def:
                step_definitions_files = [snapshot_step_def]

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

    @staticmethod
    def _log_pre_execution_gate(gate_result: dict) -> None:
        auto_fixes = gate_result.get("auto_fixes_applied", [])
        if auto_fixes:
            log.info(f"  │  🔧 Correções automáticas aplicadas:")
            for correction in auto_fixes[:3]:
                log.info(f"  │     • {correction}")

        for stage in gate_result.get("stages", []):
            icon = "✓" if stage.get("passed") else "✗"
            blocking = " [bloqueante]" if stage.get("blocking") else ""
            log.info(f"  │  {icon} {stage.get('name')}: {stage.get('summary')}{blocking}")

        if gate_result.get("blocking_reasons"):
            log.warning(
                f"  │  ⚠️  {len(gate_result['blocking_reasons'])} bloqueio(s) detectado(s) no gate pré-execução:"
            )
            for reason in gate_result["blocking_reasons"][:3]:
                log.warning(f"  │     [{reason['stage']}] {reason['message']}")
                for issue in reason.get("issues", [])[:2]:
                    log.warning(f"  │       - {issue}")
                for missing_step in reason.get("missing_steps", [])[:2]:
                    log.warning(f"  │       - missing: {missing_step}")
        else:
            log.info(f"  │  ✓ Gate pré-execução: OK")

    @staticmethod
    def _build_pre_execution_error_log(gate_result: dict) -> str:
        lines = [
            "=== FALHA NO GATE PRÉ-EXECUÇÃO ===",
            "",
            "Resumo das etapas:",
        ]
        for stage in gate_result.get("stages", []):
            status = "PASS" if stage.get("passed") else "FAIL"
            lines.append(f"- [{status}] {stage.get('name')}: {stage.get('summary')}")

        lines.append("")
        lines.append("Bloqueios:")
        for reason in gate_result.get("blocking_reasons", []):
            lines.append(f"- [{reason['stage']}] {reason['message']}")
            for issue in reason.get("issues", []):
                lines.append(f"  - {issue}")
            for missing_step in reason.get("missing_steps", []):
                lines.append(f"  - missing_step: {missing_step}")
            patterns = reason.get("patterns", [])
            if patterns:
                lines.append(f"  - patterns_extraidos: {patterns[:10]}")

        lines.append("")
        lines.append("⚠️ Docker não será executado até o código passar no gate local.")
        return "\n".join(lines)

    @staticmethod
    def _classify_pre_execution_failure_reason(primary_blocker: str | None) -> str:
        if primary_blocker == "syntax":
            return "syntax"
        if primary_blocker == "language":
            return "pre_execution_language"
        if primary_blocker == "step_coverage":
            return "pre_execution_step_coverage"
        if primary_blocker == "compilation":
            return "pre_execution_compilation"
        if primary_blocker == "lint":
            return "pre_execution_lint"
        if primary_blocker == "typecheck":
            return "pre_execution_typecheck"
        if primary_blocker == "focused_tests":
            return "pre_execution_focused_tests"
        return "pre_execution_unknown"

    @staticmethod
    def _classify_failure_reason(analysis: ErrorAnalysis, metrics: dict, docker_result: dict | None = None) -> str:
        """Classifica motivo principal de falha para análise posterior."""
        category = (analysis.primary_category or "").lower()
        if docker_result and docker_result.get("returncode") == -1:
            return "infra_timeout"
        if not category:
            return "unknown"
        if "timeout" in category or "docker_daemon" in category or "connection_refused" in category:
            return "infra_timeout"
        if "syntax" in category:
            return "syntax"
        if "pending" in category or "undefined" in category:
            return "pending_step"
        if "missing_module" in category or "package" in category or "gem" in category:
            return "missing_module"
        if "type" in category or "reference" in category or "not_defined" in category:
            return "runtime"
        if "assertion" in category or "test_failed" in category:
            return "assertion"

        steps = (metrics or {}).get("steps", {})
        if steps.get("undefined", 0) > 0:
            return "pending_step"
        if steps.get("failed", 0) > 0:
            return "failed_step"
        return category

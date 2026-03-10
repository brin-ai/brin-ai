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
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from src.agents.correction_agent import CorrectionAgent
from src.agents.planning_agent import ExecutionPlan, PlanningAgent
from src.agents.steps_agent import StepsAgent
from src.core.docker_runner import run_docker
from src.core.error_analysis import AttemptRecord, ErrorAnalysis, ErrorHistory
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
        max_attempts:      int = 4,
        docker_timeout:    int = 600,
        dry_run:           bool = False,
    ):
        self.planning_agent   = planning_agent
        self.steps_agent      = steps_agent
        self.correction_agent = correction_agent
        self.max_attempts     = max_attempts
        self.docker_timeout   = docker_timeout
        self.dry_run          = dry_run

        # Memória cross-snapshot por repositório
        self._repo_histories: dict[str, ErrorHistory] = {}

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
        log.info(f"    📁 {snapshot_path}")
        log.info(f"    🎯 Cenário: {snapshot.get('scenario_name', '?')}")
        log.info(f"    🔁 Máx. tentativas: {self.max_attempts}")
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
                    # Primeira tentativa (ou ciclo detectado): StepsAgent gera do zero
                    merged_history = self._merge_histories(repo_history, local_history)
                    current_code = self.steps_agent.generate(
                        plan,
                        error_history=merged_history if merged_history.attempt_count > 0 else (
                            repo_history if repo_history.attempt_count > 0 else None
                        ),
                    )
                else:
                    # Tentativas seguintes: CorrectionAgent corrige com histórico completo
                    # Mescla histórico local + repo para contexto máximo
                    merged_history = self._merge_histories(repo_history, local_history)
                    current_code = self.correction_agent.correct(
                        plan=plan,
                        current_code=current_code or "",
                        error_log=error_log or "",
                        error_history=merged_history,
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
            except Exception as e:
                log.error(f"  │  ❌ Erro ao salvar: {e}")
                result["attempts_log"].append({
                    "attempt": attempt, "phase": phase, "error": str(e),
                })
                log.info(f"  └{'─'*60}")
                continue

            # ── Dry-run: pula Docker ───────────────────────────────────────
            if self.dry_run:
                result["success"]    = True
                result["final_code"] = current_code
                log.info(f"  │  🔬 Dry-run: execução Docker ignorada.")
                log.info(f"  └{'─'*60}")
                break

            # ── FASE 3: Docker ─────────────────────────────────────────────
            log.info(f"  │  🐳 Executando Docker ({len(plan.docker_commands)} cmd)...")
            docker_result = run_docker(
                plan.docker_commands, cwd=snapshot_path, timeout=self.docker_timeout
            )
            error_log = docker_result["full_log"]
            passed    = tests_passed(docker_result)
            metrics   = parse_cucumber_output(error_log)
            elapsed   = (datetime.now() - attempt_start).seconds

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

        return result

    # ── helpers ──────────────────────────────────────────────────────────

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

"""
EvaluationHarness — infraestrutura que executa avaliações end-to-end para BrinAI.

O harness:
  1. Recebe uma EvalSuite com tasks
  2. Executa n_trials por task (Pipeline.run() independente por trial)
  3. Aplica todos os graders em cada trial
  4. Calcula métricas pass@k e pass^k
  5. Agrega resultados em SuiteResult

Cada trial é isolada: começa de um ambiente limpo (sem estado compartilhado).
Isso evita que resultados de uma trial contaminem as seguintes.

Para BrinAI, o ambiente é isolado porque cada Pipeline.run() recria os arquivos
no snapshot_path e executa Docker com estado limpo.

Referência: "Demystifying Evals for AI Agents" — Anthropic Engineering, 2025
  "An evaluation harness is the infrastructure that runs evals end-to-end.
   It provides instructions and tools, runs tasks concurrently, records all
   the steps, grades outputs, and aggregates results."
  "Each trial should be 'isolated' by starting from a clean environment."
"""

from __future__ import annotations

import concurrent.futures
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from src.eval.graders.base import BaseGrader
from src.eval.metrics import aggregate_suite_metrics, compute_task_metrics
from src.eval.suite import EvalSuite
from src.eval.task import EvalTask, TaskResult, Transcript, Trial
from src.utils.logger import log


# ─────────────────────────────────────────────────────────────────────────────
# SuiteResult
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SuiteResult:
    """Resultado completo de uma rodada da evaluation harness em uma EvalSuite."""
    suite_name:   str
    suite_type:   str
    task_results: List[TaskResult] = field(default_factory=list)
    aggregate:    Dict[str, Any]   = field(default_factory=dict)
    started_at:   str = field(default_factory=lambda: datetime.now().isoformat())
    finished_at:  Optional[str] = None
    n_trials:     int = 1
    harness_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_tasks(self) -> int:
        return len(self.task_results)

    @property
    def success_rate(self) -> float:
        return self.aggregate.get("success_rate", 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# EvaluationHarness
# ─────────────────────────────────────────────────────────────────────────────

class EvaluationHarness:
    """
    Harness principal do sistema de avaliação BrinAI.

    Orquestra a execução de múltiplas trials por task, aplicação de graders
    e cálculo de métricas estatísticas (pass@k, pass^k).

    Uso típico:
        harness = EvaluationHarness(pipeline=pipeline, graders=[...])
        suite   = EvalSuite.from_jsonl("data/sample.jsonl")
        result  = harness.run_suite(suite, n_trials=3)
    """

    def __init__(
        self,
        pipeline:      Any,              # Pipeline instance
        graders:       Sequence[BaseGrader],
        max_workers:   int = 1,          # >1 habilita paralelismo entre tasks
        max_k:         int = 5,          # k máximo para pass@k / pass^k
        verbose:       bool = True,
    ):
        """
        Args:
            pipeline:    Instância de Pipeline (BrinAI) que executa cada trial
            graders:     Lista de graders a aplicar em cada trial
            max_workers: Número de workers para paralelismo (1 = sequencial)
                         ⚠️  Use max_workers=1 se o pipeline usa Docker compartilhado
            max_k:       k máximo para calcular pass@k e pass^k
            verbose:     Imprime progresso no log
        """
        self.pipeline    = pipeline
        self.graders     = list(graders)
        self.max_workers = max_workers
        self.max_k       = max_k
        self.verbose     = verbose

    # ── API pública ───────────────────────────────────────────────────────────

    def run_suite(self, suite: EvalSuite, n_trials: int = 1) -> SuiteResult:
        """
        Executa a avaliação completa para todas as tasks da suite.

        Args:
            suite:    EvalSuite com tasks a avaliar
            n_trials: Número de trials por task (para pass@k / pass^k)

        Returns:
            SuiteResult com métricas agregadas
        """
        result = SuiteResult(
            suite_name   = suite.name,
            suite_type   = suite.suite_type,
            n_trials     = n_trials,
            harness_meta = {
                "graders":     [g.name for g in self.graders],
                "max_workers": self.max_workers,
                "max_k":       self.max_k,
                "n_tasks":     len(suite),
            },
        )

        log.info(f"\n{'═'*70}")
        log.info(f"🧪  EVALUATION HARNESS — {suite.name!r}  [{suite.suite_type}]")
        log.info(f"    Tasks    : {len(suite)}")
        log.info(f"    Trials   : {n_trials} por task")
        log.info(f"    Graders  : {', '.join(g.name for g in self.graders)}")
        log.info(f"    Workers  : {self.max_workers}")
        log.info(f"{'═'*70}")

        if self.max_workers > 1:
            task_results = self._run_parallel(list(suite), n_trials)
        else:
            task_results = self._run_sequential(list(suite), n_trials)

        result.task_results = task_results
        result.aggregate    = aggregate_suite_metrics(task_results)
        result.finished_at  = datetime.now().isoformat()

        self._log_summary(result)
        return result

    def run_task(self, task: EvalTask, n_trials: int = 1) -> TaskResult:
        """
        Executa avaliação de uma única task com n_trials.

        Args:
            task:     EvalTask com snapshot e graders
            n_trials: Número de trials a executar

        Returns:
            TaskResult com trials, pass@k e pass^k calculados
        """
        task_result = TaskResult(task=task)

        for trial_num in range(1, n_trials + 1):
            if self.verbose:
                log.info(
                    f"\n  [Task {task.id[:50]}] "
                    f"Trial {trial_num}/{n_trials}"
                )
            trial = self._execute_trial(task, trial_num)
            task_result.trials.append(trial)

        compute_task_metrics(task_result, max_k=self.max_k)
        return task_result

    # ── Execução de trials ────────────────────────────────────────────────────

    def _execute_trial(self, task: EvalTask, trial_num: int) -> Trial:
        """Executa uma única trial: pipeline + graders."""
        started_at = datetime.now().isoformat()

        # Injeta feature_content no pipeline_result para graders que precisam
        snapshot = dict(task.snapshot)

        try:
            pipeline_result = self.pipeline.run(snapshot)
        except Exception as e:
            pipeline_result = {
                "repository":    task.repository,
                "language":      task.language,
                "scenario_name": task.scenario_name,
                "success":       False,
                "attempts":      0,
                "attempts_log":  [],
                "final_code":    None,
                "cucumber_metrics": None,
                "error":         f"Pipeline falhou: {type(e).__name__}: {e}",
            }
            log.error(f"    ❌ Pipeline falhou (trial {trial_num}): {e}")

        # Injeta feature_content no resultado para graders de cobertura/qualidade
        pipeline_result["feature_content"] = task.feature_content
        pipeline_result["_snapshot"]       = task.snapshot

        transcript = Transcript(pipeline_result=pipeline_result)
        trial      = Trial(
            task_id    = task.id,
            trial_num  = trial_num,
            transcript = transcript,
            started_at = started_at,
        )

        # Aplica graders
        for grader in self.graders:
            try:
                gr = grader.grade(trial)
            except Exception as e:
                gr = grader._make_result(
                    score=0.0,
                    assertions=[],
                    error=f"{type(e).__name__}: {e}\n{traceback.format_exc()[-400:]}",
                )
                log.warning(f"    ⚠️  Grader '{grader.name}' falhou: {e}")

            trial.grader_results[grader.name] = gr

        trial.finished_at = datetime.now().isoformat()

        if self.verbose:
            status = "✅" if trial.passed else "❌"
            scores = "  ".join(
                f"{n}={r.score:.2f}" for n, r in trial.grader_results.items()
            )
            log.info(f"    {status} Trial {trial_num}: {scores} | attempts={transcript.attempts}")

        return trial

    # ── Execução sequencial / paralela ────────────────────────────────────────

    def _run_sequential(
        self, tasks: List[EvalTask], n_trials: int
    ) -> List[TaskResult]:
        results = []
        for i, task in enumerate(tasks, 1):
            log.info(f"\n[{i}/{len(tasks)}] {task.id}")
            tr = self.run_task(task, n_trials)
            results.append(tr)
        return results

    def _run_parallel(
        self, tasks: List[EvalTask], n_trials: int
    ) -> List[TaskResult]:
        results: List[Optional[TaskResult]] = [None] * len(tasks)
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futures = {
                ex.submit(self.run_task, task, n_trials): i
                for i, task in enumerate(tasks)
            }
            for future in concurrent.futures.as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    log.error(f"  ❌ Task {tasks[idx].id} falhou: {e}")
                    results[idx] = TaskResult(task=tasks[idx])

        return [r for r in results if r is not None]

    # ── Log de resumo ─────────────────────────────────────────────────────────

    def _log_summary(self, result: SuiteResult) -> None:
        agg = result.aggregate
        log.info(f"\n{'═'*70}")
        log.info(f"📊  RESULTADO — {result.suite_name!r}")
        log.info(f"{'═'*70}")
        log.info(f"  Tasks         : {agg.get('n_tasks', 0)}")
        log.info(f"  Trials totais : {agg.get('n_trials_total', 0)}")
        log.info(f"  Success rate  : {agg.get('success_rate', 0)*100:.1f}%")

        pass_at = agg.get("pass_at", {})
        if pass_at:
            metrics_str = "  ".join(
                f"pass@{k}={v*100:.1f}%" for k, v in sorted(pass_at.items())
            )
            log.info(f"  {metrics_str}")

        pass_k_all = agg.get("pass_k_all", {})
        if pass_k_all:
            consistency_str = "  ".join(
                f"pass^{k}={v*100:.1f}%" for k, v in sorted(pass_k_all.items())
            )
            log.info(f"  {consistency_str}")

        by_lang = agg.get("by_language", {})
        if by_lang:
            log.info(f"")
            log.info(f"  Por linguagem:")
            for lang, stats in sorted(by_lang.items()):
                log.info(
                    f"    {lang:<10} {stats['n_success']}/{stats['n_tasks']} tasks "
                    f"({stats['success_rate']*100:.0f}%)"
                )

        by_grader = agg.get("by_grader", {})
        if by_grader:
            log.info(f"")
            log.info(f"  Por grader:")
            for gname, gscore in sorted(by_grader.items()):
                bar = "█" * int(gscore * 10) + "░" * (10 - int(gscore * 10))
                log.info(f"    {gname:<20} [{bar}] {gscore*100:.1f}%")

        log.info(f"{'═'*70}\n")

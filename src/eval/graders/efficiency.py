"""
EfficiencyGrader — grader de transcript baseado em eficiência de execução.

Tipo: code-based (análise do transcript)

Avalia aspectos operacionais da execução do agente:
  1. Eficiência de tentativas — quantas tentativas foram necessárias?
  2. Eficiência de tempo      — quão rápido o agente completou a task?
  3. Taxa de correção          — o agente corrigiu erros progressivamente?

O transcript é o registro completo de todas as chamadas de ferramenta,
tentativas de geração/correção e estados intermediários.

Referência: "Demystifying Evals for AI Agents" — Anthropic Engineering, 2025
  "tracked_metrics: n_turns, n_toolcalls, n_total_tokens, latency"
  "A support agent that correctly identifies the problem and verifies the
   customer but fails to process a refund is meaningfully better than one
   that fails immediately. It's important to represent this continuum."
"""

from __future__ import annotations

from src.eval.graders.base import BaseGrader
from src.eval.task import Assertion, GraderResult, Trial

# Benchmark de tempo: tarefa concluída em até 120s = eficiência máxima
_TIME_BENCHMARK_S = 120.0
# Tentativas máximas configuradas no pipeline (padrão do sistema)
_MAX_ATTEMPTS_DEFAULT = 4


class EfficiencyGrader(BaseGrader):
    """
    Grader de transcript: mede eficiência operacional do agente.

    Não penaliza um agente que falhou — esse papel é do CucumberGrader.
    Aqui medimos COMO o agente chegou ao resultado, incentivando soluções
    diretas e rápidas (pass@1 ou menos tentativas).

    Score ponderado:
      - Eficiência de tentativas:  50%
      - Eficiência de tempo:       30%
      - Progressão de correção:    20%
    """

    grader_type    = "code"
    pass_threshold = 0.4   # Limiar mais baixo — eficiência é um bônus
    name           = "efficiency"

    W_ATTEMPTS    = 0.50
    W_TIME        = 0.30
    W_PROGRESSION = 0.20

    def __init__(
        self,
        max_attempts:   int   = _MAX_ATTEMPTS_DEFAULT,
        time_benchmark: float = _TIME_BENCHMARK_S,
    ):
        self.max_attempts   = max_attempts
        self.time_benchmark = time_benchmark

    def grade(self, trial: Trial) -> GraderResult:
        transcript    = trial.transcript
        attempts      = transcript.attempts
        elapsed_s     = transcript.elapsed_s
        attempts_log  = transcript.attempts_log

        assertions: list[Assertion] = []

        # ── 1. Eficiência de tentativas ──────────────────────────────────────
        # 1 tentativa → 1.0; max_attempts tentativas → 1/max_attempts
        # Fórmula: (max + 1 - attempts) / max_attempts
        if attempts == 0:
            attempt_score = 0.0
            attempt_label = "Sem tentativas registradas"
        else:
            attempt_score = max(0.0, (self.max_attempts + 1 - attempts) / self.max_attempts)
            attempt_label = (
                f"{attempts} tentativa(s) — "
                + ("sem re-geração" if attempts == 1 else f"{attempts - 1} correção(ões)")
            )

        assertions.append(Assertion(
            name   = "attempt_efficiency",
            passed = attempt_score >= 0.5,
            score  = attempt_score,
            detail = attempt_label,
        ))

        # ── 2. Eficiência de tempo ────────────────────────────────────────────
        if elapsed_s <= 0:
            time_score = 0.5   # Sem dados de tempo — neutro
            time_label = "Dados de tempo indisponíveis"
        elif elapsed_s <= self.time_benchmark:
            time_score = 1.0 - (elapsed_s / self.time_benchmark) * 0.4
            # Escala de 1.0 (0s) a 0.6 (benchmark)
            time_score = max(0.6, time_score)
            time_label = f"{elapsed_s:.0f}s ≤ benchmark ({self.time_benchmark:.0f}s)"
        else:
            # Acima do benchmark — decai linearmente até 0 em 2x o benchmark
            excess_ratio = (elapsed_s - self.time_benchmark) / self.time_benchmark
            time_score   = max(0.0, 0.6 - excess_ratio * 0.6)
            time_label   = f"{elapsed_s:.0f}s > benchmark ({self.time_benchmark:.0f}s)"

        assertions.append(Assertion(
            name   = "time_efficiency",
            passed = time_score >= 0.4,
            score  = time_score,
            detail = time_label,
        ))

        # ── 3. Progressão de correção (sem ciclos de erro) ────────────────────
        progression_score = self._score_progression(attempts_log)
        assertions.append(Assertion(
            name   = "error_progression",
            passed = progression_score >= 0.5,
            score  = progression_score,
            detail = self._describe_progression(attempts_log),
        ))

        # ── Score composto ────────────────────────────────────────────────────
        score = (
            self.W_ATTEMPTS    * assertions[0].score
            + self.W_TIME        * assertions[1].score
            + self.W_PROGRESSION * assertions[2].score
        )

        return self._make_result(
            score      = score,
            assertions = assertions,
            details    = {
                "attempts":   attempts,
                "elapsed_s":  elapsed_s,
                "max_attempts": self.max_attempts,
                "time_benchmark_s": self.time_benchmark,
                "n_phases": {
                    "generation":  sum(1 for a in attempts_log if a.get("phase") == "geração"),
                    "correction":  sum(1 for a in attempts_log if a.get("phase") == "correção"),
                    "regeneration": sum(1 for a in attempts_log if a.get("phase") == "regeneração"),
                },
            },
        )

    # ── helpers ──────────────────────────────────────────────────────────────

    def _score_progression(self, attempts_log: list) -> float:
        """
        Verifica se o agente progrediu na resolução de erros.

        Penaliza ciclos (mesmo erro repetido), incentiva categorias de erro distintas.
        """
        if not attempts_log:
            return 0.5

        failed_attempts = [a for a in attempts_log if not a.get("passed", False)]
        if not failed_attempts:
            return 1.0   # Passou na primeira — sem ciclos

        categories = []
        for a in failed_attempts:
            ea = a.get("error_analysis") or {}
            categories.append(ea.get("primary_category", "unknown"))

        # Proporção de categorias únicas = diversidade de erros = progressão
        n_unique   = len(set(categories))
        n_total    = len(categories)
        uniqueness = n_unique / n_total if n_total else 1.0

        # Penaliza sequências consecutivas do mesmo erro (ciclos)
        consecutive_max = 1
        current_run     = 1
        for i in range(1, len(categories)):
            if categories[i] == categories[i - 1]:
                current_run += 1
                consecutive_max = max(consecutive_max, current_run)
            else:
                current_run = 1

        cycle_penalty = max(0.0, 1.0 - (consecutive_max - 1) * 0.3)

        return uniqueness * cycle_penalty

    def _describe_progression(self, attempts_log: list) -> str:
        if not attempts_log:
            return "Sem log de tentativas"
        failed = [a for a in attempts_log if not a.get("passed", False)]
        if not failed:
            return "Passou sem falhas intermediárias"
        categories = [
            (a.get("error_analysis") or {}).get("primary_category", "?")
            for a in failed
        ]
        return f"Erros: {' → '.join(categories)}"

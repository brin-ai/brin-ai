"""
CucumberGrader — grader determinístico baseado nos resultados do Docker/Cucumber.

Tipo: code-based (determinístico, rápido, reproduzível)

Avalia:
  1. Sucesso geral da execução (passou/falhou)
  2. Taxa de cenários passados
  3. Taxa de steps passados
  4. Ausência de steps undefined (cobertura de implementação)

Referência: "Demystifying Evals for AI Agents" — Anthropic Engineering, 2025
  "Deterministic graders are natural for coding agents because software is
   generally straightforward to evaluate: does the code run and do the tests pass?"
"""

from __future__ import annotations

from src.eval.graders.base import BaseGrader
from src.eval.task import Assertion, GraderResult, Trial


class CucumberGrader(BaseGrader):
    """
    Grader determinístico primário: Docker executa os testes Cucumber reais.

    É o grader mais importante para BrinAI — verifica o *outcome* (estado
    final do ambiente), não apenas o transcript.

    Scoring (ponderado):
      - Execução geral (passou):       40%
      - Cenários passados / total:     35%
      - Steps passados / total:        25%
    """

    grader_type     = "code"
    pass_threshold  = 0.5
    name            = "cucumber"

    # Pesos das dimensões
    W_EXECUTION = 0.40
    W_SCENARIOS = 0.35
    W_STEPS     = 0.25

    def grade(self, trial: Trial) -> GraderResult:
        transcript = trial.transcript
        result     = transcript.pipeline_result
        metrics    = transcript.cucumber_metrics

        assertions: list[Assertion] = []

        # ── 1. Execução geral ────────────────────────────────────────────────
        execution_passed = transcript.success
        assertions.append(Assertion(
            name   = "execution_passed",
            passed = execution_passed,
            score  = 1.0 if execution_passed else 0.0,
            detail = "Docker/Cucumber retornou sucesso" if execution_passed
                     else f"Falhou após {transcript.attempts} tentativa(s): {result.get('error', '')}",
        ))

        # ── 2. Cenários ──────────────────────────────────────────────────────
        sc           = metrics.get("scenarios", {})
        sc_passed    = sc.get("passed", 0)
        sc_total     = sc.get("total", sc_passed + sc.get("failed", 0))
        sc_undefined = sc.get("undefined", 0)

        sc_score = (sc_passed / sc_total) if sc_total > 0 else (1.0 if execution_passed else 0.0)

        assertions.append(Assertion(
            name   = "scenarios_passed",
            passed = sc_passed > 0 and sc.get("failed", 0) == 0 and sc_undefined == 0,
            score  = sc_score,
            detail = f"{sc_passed}/{sc_total} cenários passaram"
                     + (f" | {sc_undefined} undefined" if sc_undefined else ""),
        ))

        # ── 3. Steps ─────────────────────────────────────────────────────────
        st           = metrics.get("steps", {})
        st_passed    = st.get("passed", 0)
        st_total     = st.get("total", st_passed + st.get("failed", 0) + st.get("skipped", 0))
        st_undefined = st.get("undefined", 0)

        st_score = (st_passed / st_total) if st_total > 0 else (1.0 if execution_passed else 0.0)

        assertions.append(Assertion(
            name   = "steps_passed",
            passed = st_passed > 0 and st.get("failed", 0) == 0 and st_undefined == 0,
            score  = st_score,
            detail = f"{st_passed}/{st_total} steps passaram"
                     + (f" | {st_undefined} undefined" if st_undefined else ""),
        ))

        # ── Score composto ────────────────────────────────────────────────────
        score = (
            self.W_EXECUTION * assertions[0].score
            + self.W_SCENARIOS * assertions[1].score
            + self.W_STEPS     * assertions[2].score
        )

        return self._make_result(
            score      = score,
            assertions = assertions,
            details    = {
                "scenarios": sc,
                "steps":     st,
                "attempts":  transcript.attempts,
                "duration":  metrics.get("duration"),
            },
        )

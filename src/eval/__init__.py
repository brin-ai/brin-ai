"""
BrinAI — pacote de avaliação de agentes.

Implementação fiel à metodologia descrita em:
  Anthropic Engineering — "Demystifying Evals for AI Agents"
  https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents

Estrutura:
  EvalTask      — caso de teste com inputs e critérios de sucesso
  Trial         — uma execução do agente sobre uma task
  Transcript    — registro completo de uma trial
  GraderResult  — resultado de um grader para uma dimensão da performance
  TaskResult    — resultado agregado de múltiplas trials

  EvalSuite         — coleção de tasks (capability | regression)
  EvaluationHarness — infraestrutura que executa evals end-to-end
  SuiteResult       — resultado de uma rodada completa da harness

  CucumberGrader     — grader determinístico (code-based)
  StepCoverageGrader — grader de cobertura estática (code-based)
  EfficiencyGrader   — grader de transcript (code-based)
  CodeQualityGrader  — grader LLM-as-judge (model-based)

  pass_at_k     — estimador não-viesado de pass@k (Chen et al., 2021)
  pass_k_all    — probabilidade de consistência pass^k (τ-Bench, 2024)

  EvalReporter  — relatório Rich + JSON
"""

from src.eval.task import (
    Assertion,
    EvalTask,
    GraderResult,
    TaskResult,
    Transcript,
    Trial,
)
from src.eval.suite import EvalSuite
from src.eval.harness import EvaluationHarness, SuiteResult
from src.eval.reporter import EvalReporter
from src.eval.metrics import pass_at_k, pass_k_all, compute_task_metrics, aggregate_suite_metrics
from src.eval.graders.cucumber import CucumberGrader
from src.eval.graders.coverage import StepCoverageGrader
from src.eval.graders.efficiency import EfficiencyGrader
from src.eval.graders.quality import CodeQualityGrader

__all__ = [
    # Estruturas de dados
    "Assertion",
    "EvalTask",
    "GraderResult",
    "TaskResult",
    "Transcript",
    "Trial",
    # Suite e Harness
    "EvalSuite",
    "EvaluationHarness",
    "SuiteResult",
    # Reporter
    "EvalReporter",
    # Métricas
    "pass_at_k",
    "pass_k_all",
    "compute_task_metrics",
    "aggregate_suite_metrics",
    # Graders
    "CucumberGrader",
    "StepCoverageGrader",
    "EfficiencyGrader",
    "CodeQualityGrader",
]

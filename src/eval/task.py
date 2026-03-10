"""
Estruturas de dados nucleares do sistema de avaliação BrinAI.

Nomenclatura alinhada com:
  Anthropic Engineering — "Demystifying Evals for AI Agents"
  https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents

  - Task       : um caso de teste com entradas definidas e critérios de sucesso
  - Trial      : uma execução do agente sobre uma task (um pipeline.run())
  - Transcript : registro completo de uma trial (outputs, tentativas, logs)
  - GraderResult : pontuação atribuída por um grader a um aspecto da performance
  - TaskResult : resultado agregado de múltiplas trials para uma task
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# GraderResult
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Assertion:
    """Uma verificação atômica dentro de um grader."""
    name:    str
    passed:  bool
    score:   float          # 0.0 – 1.0
    detail:  str = ""


@dataclass
class GraderResult:
    """
    Resultado de um único grader para uma trial.

    score  : 0.0 (falha total) a 1.0 (sucesso total)
    passed : True se score >= threshold do grader
    """
    grader_name:  str
    score:        float                      # 0.0 – 1.0
    passed:       bool
    assertions:   List[Assertion] = field(default_factory=list)
    details:      Dict[str, Any]  = field(default_factory=dict)
    grader_type:  str = "code"              # "code" | "model" | "human"
    error:        Optional[str] = None      # Mensagem se o grader falhou internamente


# ─────────────────────────────────────────────────────────────────────────────
# Transcript / Trial
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Transcript:
    """
    Registro completo de uma trial: toda a sequência de tentativas, logs,
    código gerado e estado final do ambiente.

    Equivalente ao "transcript" / "trace" / "trajectory" da literatura.
    Para BrinAI, este é o `pipeline_result` retornado por Pipeline.run().
    """
    pipeline_result:  Dict[str, Any]        # Saída bruta de Pipeline.run()

    @property
    def success(self) -> bool:
        return bool(self.pipeline_result.get("success", False))

    @property
    def attempts(self) -> int:
        return int(self.pipeline_result.get("attempts", 0))

    @property
    def elapsed_s(self) -> float:
        """Tempo total em segundos (estimado a partir de attempts_log)."""
        logs = self.pipeline_result.get("attempts_log", [])
        return float(sum(a.get("elapsed_s", 0) for a in logs))

    @property
    def final_code(self) -> Optional[str]:
        return self.pipeline_result.get("final_code")

    @property
    def cucumber_metrics(self) -> Dict[str, Any]:
        return self.pipeline_result.get("cucumber_metrics") or {}

    @property
    def attempts_log(self) -> List[Dict[str, Any]]:
        return self.pipeline_result.get("attempts_log", [])

    @property
    def language(self) -> str:
        return self.pipeline_result.get("language", "unknown")

    @property
    def repository(self) -> str:
        return self.pipeline_result.get("repository", "unknown")


@dataclass
class Trial:
    """
    Uma tentativa de execução do agente sobre uma EvalTask.

    Cada trial corresponde a uma chamada Pipeline.run() independente.
    Múltiplas trials por task permitem calcular pass@k e pass^k.
    """
    task_id:        str
    trial_num:      int                     # 1-indexed
    transcript:     Transcript
    grader_results: Dict[str, GraderResult] = field(default_factory=dict)
    started_at:     str = field(default_factory=lambda: datetime.now().isoformat())
    finished_at:    Optional[str] = None

    @property
    def passed(self) -> bool:
        """A trial é bem-sucedida se o Cucumber passou (grader primário)."""
        return self.transcript.success

    @property
    def composite_score(self) -> float:
        """Média dos scores de todos os graders (excluindo falhas internas)."""
        valid = [r.score for r in self.grader_results.values() if r.error is None]
        return sum(valid) / len(valid) if valid else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# EvalTask
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalTask:
    """
    Um caso de teste (task / problem) do sistema de avaliação.

    Contém o snapshot do dataset JSONL mais metadados de avaliação.
    Um bom task deve ser passável por um agente que segue as instruções
    corretamente, e dois especialistas devem chegar ao mesmo veredito
    (passou / falhou) de forma independente.
    """
    id:           str
    snapshot:     Dict[str, Any]            # Entrada para Pipeline.run()
    suite_type:   str = "capability"        # "capability" | "regression"
    tags:         List[str] = field(default_factory=list)

    @property
    def language(self) -> str:
        return self.snapshot.get("language", "unknown")

    @property
    def repository(self) -> str:
        return self.snapshot.get("repository", "unknown")

    @property
    def scenario_name(self) -> str:
        return self.snapshot.get("scenario_name", "?")

    @property
    def feature_content(self) -> str:
        return self.snapshot.get("feature_content", "")


# ─────────────────────────────────────────────────────────────────────────────
# TaskResult
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TaskResult:
    """
    Resultado agregado de múltiplas trials para uma task.

    Inclui métricas pass@k e pass^k calculadas sobre o conjunto de trials.
    """
    task:          EvalTask
    trials:        List[Trial] = field(default_factory=list)

    # Métricas agregadas (preenchidas por metrics.py)
    pass_at:       Dict[int, float] = field(default_factory=dict)   # k -> pass@k
    pass_k_all:    Dict[int, float] = field(default_factory=dict)   # k -> pass^k
    grader_scores: Dict[str, float] = field(default_factory=dict)   # grader -> média

    @property
    def n_trials(self) -> int:
        return len(self.trials)

    @property
    def n_successes(self) -> int:
        return sum(1 for t in self.trials if t.passed)

    @property
    def success_rate(self) -> float:
        return self.n_successes / self.n_trials if self.n_trials else 0.0

    @property
    def avg_attempts(self) -> float:
        if not self.trials:
            return 0.0
        return sum(t.transcript.attempts for t in self.trials) / len(self.trials)

    @property
    def avg_elapsed_s(self) -> float:
        if not self.trials:
            return 0.0
        return sum(t.transcript.elapsed_s for t in self.trials) / len(self.trials)

"""
BaseGrader — classe base abstrata para todos os graders do sistema de avaliação.

Um grader é um componente de lógica de pontuação que avalia algum aspecto
da performance do agente. Uma task pode ter múltiplos graders, cada um com
múltiplas assertions (checks).

Referência: "Demystifying Evals for AI Agents" — Anthropic Engineering, 2025
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.eval.task import GraderResult, Trial


class BaseGrader(ABC):
    """
    Classe base para graders de agentes de IA.

    Subclasses implementam `grade(trial) -> GraderResult`.

    Tipos de grader (conforme Anthropic):
      - "code"  : determinístico, barato, reproduzível (ex.: testes, análise estática)
      - "model" : LLM-as-judge, flexível, requer calibração com humanos
      - "human" : padrão ouro, lento e caro
    """

    grader_type: str = "code"   # "code" | "model" | "human"
    pass_threshold: float = 0.5  # Score mínimo para passed=True

    @property
    @abstractmethod
    def name(self) -> str:
        """Identificador único do grader."""
        ...

    @abstractmethod
    def grade(self, trial: Trial) -> GraderResult:
        """
        Avalia uma trial e retorna o resultado.

        Args:
            trial: Trial com transcript e (opcionalmente) resultados de outros graders.

        Returns:
            GraderResult com score 0.0-1.0, passed, assertions e details.
        """
        ...

    def _make_result(
        self,
        score: float,
        assertions: list,
        details: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> GraderResult:
        """Helper para construir GraderResult padronizado."""
        return GraderResult(
            grader_name=self.name,
            score=max(0.0, min(1.0, score)),
            passed=score >= self.pass_threshold,
            assertions=assertions,
            details=details or {},
            grader_type=self.grader_type,
            error=error,
        )

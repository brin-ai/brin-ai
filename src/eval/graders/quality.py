"""
CodeQualityGrader — grader baseado em LLM (model-based) para avaliação
da qualidade do código gerado pelo agente.

Tipo: model-based (LLM-as-judge com rubrica estruturada)

Usa o mesmo modelo Ollama do sistema principal para avaliar o código gerado
contra uma rubrica de 5 dimensões. Retorna JSON estruturado para evitar
alucinações e garantir rastreabilidade.

IMPORTANTE: graders LLM devem ser calibrados periodicamente com julgamentos
humanos para garantir alinhamento com a qualidade real do código.

Referência: "Demystifying Evals for AI Agents" — Anthropic Engineering, 2025
  "Model-based graders with clear rubrics can assess behaviors like how the
   agent calls tools or interacts with the user."
  "LLM-as-judge graders should be closely calibrated with human experts."
"""

from __future__ import annotations

import json
import re
import traceback
from typing import Any, Dict, Optional

from src.agents import agent_telemetry as telem
from src.core.llm_costs import usage_to_cost_block
from src.eval.graders.base import BaseGrader
from src.eval.task import Assertion, GraderResult, Trial


# ─────────────────────────────────────────────────────────────────────────────
# Rubrica de avaliação
# ─────────────────────────────────────────────────────────────────────────────

QUALITY_RUBRIC = """
Você é um avaliador especialista em testes BDD com Cucumber. Analise o código
de step definitions gerado por um agente de IA e avalie cada dimensão abaixo.

FEATURE FILE (referência):
{feature_content}

CÓDIGO GERADO ({language}):
{generated_code}

CONTEXTO:
- Linguagem: {language}
- Repositório: {repository}
- Tentativas necessárias: {attempts}

Avalie CADA dimensão com uma nota de 0 a 10 e uma justificativa curta.
Se não tiver informação suficiente, retorne "score": null para aquela dimensão.

Dimensões:
1. step_completeness  — Todos os steps do Gherkin estão implementados?
2. code_correctness   — O código está sintaticamente e semanticamente correto?
3. idiomatic_style    — Segue convenções idiomáticas da linguagem e do Cucumber?
4. parameter_handling — Parâmetros dos steps são capturados e usados corretamente?
5. robustness         — O código é robusto (sem hardcodes frágeis, sem anti-padrões)?

Retorne APENAS JSON válido no formato:
{{
  "step_completeness":  {{"score": <0-10 ou null>, "justification": "<texto curto>"}},
  "code_correctness":   {{"score": <0-10 ou null>, "justification": "<texto curto>"}},
  "idiomatic_style":    {{"score": <0-10 ou null>, "justification": "<texto curto>"}},
  "parameter_handling": {{"score": <0-10 ou null>, "justification": "<texto curto>"}},
  "robustness":         {{"score": <0-10 ou null>, "justification": "<texto curto>"}}
}}
"""

_DIMENSIONS = [
    "step_completeness",
    "code_correctness",
    "idiomatic_style",
    "parameter_handling",
    "robustness",
]

_WEIGHTS = {
    "step_completeness":  0.30,
    "code_correctness":   0.30,
    "idiomatic_style":    0.15,
    "parameter_handling": 0.15,
    "robustness":         0.10,
}

_JSON_EXTRACT_RE = re.compile(r'\{[\s\S]*\}', re.DOTALL)


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Extrai o primeiro bloco JSON válido da resposta do LLM."""
    m = _JSON_EXTRACT_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Grader
# ─────────────────────────────────────────────────────────────────────────────

class CodeQualityGrader(BaseGrader):
    """
    Grader model-based: avalia qualidade do código via LLM com rubrica estruturada.

    Requer um LLM compatível com Ollama (ChatOllama ou similar com método invoke).
    Se o LLM não estiver disponível, retorna score=0.0 com error informativo.

    Score final = média ponderada das 5 dimensões da rubrica.
    """

    grader_type    = "model"
    pass_threshold = 0.6   # 60% de qualidade mínima
    name           = "code_quality"

    def __init__(self, llm: Any, max_code_chars: int = 3000):
        """
        Args:
            llm: instância do LLM (ChatOllama ou compatível com .invoke())
            max_code_chars: truncamento do código para caber no contexto
        """
        self.llm            = llm
        self.max_code_chars = max_code_chars

    def grade(self, trial: Trial) -> GraderResult:
        transcript = trial.transcript
        code       = transcript.final_code

        if not code:
            return self._make_result(
                score=0.0,
                assertions=[Assertion(
                    name="code_available", passed=False, score=0.0,
                    detail="Nenhum código gerado — trial falhou sem produzir output",
                )],
            )

        feature  = transcript.pipeline_result.get("feature_content", "")
        if not feature:
            snapshot = transcript.pipeline_result.get("_snapshot", {})
            feature  = snapshot.get("feature_content", "")

        # Trunca código para evitar overflow de contexto
        code_excerpt = code[:self.max_code_chars]
        if len(code) > self.max_code_chars:
            code_excerpt += f"\n... [truncado após {self.max_code_chars} chars]"

        prompt = QUALITY_RUBRIC.format(
            feature_content = feature[:2000] if feature else "(não disponível)",
            generated_code  = code_excerpt,
            language        = transcript.language,
            repository      = transcript.repository,
            attempts        = transcript.attempts,
        )

        try:
            from langchain_core.messages import HumanMessage
            response = self.llm.invoke([HumanMessage(content=prompt)])
            raw_text = response.content if hasattr(response, "content") else str(response)
            llm_usage = telem.usage_from_result({"messages": [response]}, llm=self.llm)
        except Exception as e:
            return self._make_result(
                score=0.0,
                assertions=[],
                error=f"LLM invoke falhou: {type(e).__name__}: {e}\n{traceback.format_exc()[-500:]}",
            )

        parsed = _extract_json(raw_text)
        if not parsed:
            return self._make_result(
                score=0.0,
                assertions=[],
                details={
                    "raw_llm_response": raw_text[:500],
                    "llm_usage": llm_usage,
                    "llm_cost": usage_to_cost_block(llm_usage) if llm_usage else {},
                },
                error=f"Resposta do LLM não contém JSON válido: {raw_text[:300]}",
            )

        assertions: list[Assertion] = []
        weighted_sum = 0.0
        total_weight = 0.0

        for dim in _DIMENSIONS:
            dim_data = parsed.get(dim, {})
            raw_score     = dim_data.get("score")
            justification = dim_data.get("justification", "")
            weight        = _WEIGHTS[dim]

            if raw_score is None:
                # LLM sinalizou incerteza — pula esta dimensão
                assertions.append(Assertion(
                    name=dim, passed=False, score=0.0,
                    detail=f"[inconclusivo] {justification}",
                ))
                continue

            try:
                normalized = float(raw_score) / 10.0
                normalized = max(0.0, min(1.0, normalized))
            except (TypeError, ValueError):
                normalized = 0.0

            weighted_sum  += normalized * weight
            total_weight  += weight

            assertions.append(Assertion(
                name   = dim,
                passed = normalized >= 0.6,
                score  = normalized,
                detail = justification,
            ))

        final_score = (weighted_sum / total_weight) if total_weight > 0 else 0.0

        return self._make_result(
            score      = final_score,
            assertions = assertions,
            details    = {
                "raw_llm_response": raw_text[:500],
                "llm_usage": llm_usage,
                "llm_cost": usage_to_cost_block(llm_usage) if llm_usage else {},
                "dimensions":       {
                    dim: parsed.get(dim, {}) for dim in _DIMENSIONS
                },
            },
        )

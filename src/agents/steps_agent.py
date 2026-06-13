"""StepsAgent compatível com geração unificada + aplicação de patches."""

from __future__ import annotations

from typing import List, Optional, Tuple

from src.agents.planning_agent import ExecutionPlan
from src.agents.unified_steps_agent import UnifiedStepsAgent
from src.core.diff_system import (
    CodeDiff,
    DiffApplicator,
    SearchReplaceApplicator,
    SearchReplaceEdit,
)
from src.utils.code_extractor import extract_code, sanitize_code_artifacts
from src.utils.logger import log


class StepsAgent(UnifiedStepsAgent):
    """
    Camada de compatibilidade histórica:
    - geração de steps delegada ao UnifiedStepsAgent
    - aplicação de correções via JSON diff ou SEARCH/REPLACE
    """

    def generate(self, plan: ExecutionPlan, rag_context: Optional[str] = None) -> str:
        """
        Fallback real quando o modo unificado falha por gate excessivo.

        Mantém a geração unificada como caminho principal, mas faz uma última
        tentativa relaxada para evitar ciclo specialized->fallback com a mesma falha.
        """
        try:
            return super().generate(plan, rag_context=rag_context)
        except Exception as primary_error:
            log.warning(f"  ⚠️  StepsAgent fallback relaxado acionado: {primary_error}")

            language = (plan.language or "").lower()
            if language == "nodejs":
                language = "typescript" if plan.file_extension == ".ts" else "javascript"

            steps_list = "\n".join(f"- {s}" for s in (plan.steps_to_implement or []))
            rag_section = f"\n\n## Similar examples\n{rag_context}\n" if rag_context else ""
            prompt = f"""\
Generate a COMPLETE {language} Cucumber step-definitions file.

Mandatory requirements:
1. Implement all step patterns below with executable code
2. Keep imports/requires compatible with project dependencies
3. Return raw code only, with no markdown fences and no code markers
4. Do not return explanations

Required step patterns:
{steps_list}
{rag_section}
"""

            artifact_id = self.record_prompt_artifact(
                kind="generation_steps_agent_fallback",
                system_prompt=f"You are an expert {language} BDD step-definition generator.",
                user_prompt=prompt,
                metadata={
                    "language": language,
                    "scenario_name": getattr(plan, "scenario_name", ""),
                    "primary_error": str(primary_error),
                },
            )
            raw = self.invoke_with_optional_tools(
                user_input=prompt,
                system_prompt=f"You are an expert {language} BDD step-definition generator.",
            )
            self.record_prompt_response(artifact_id, raw)

            recovered = sanitize_code_artifacts(extract_code(raw or ""))
            if not recovered.strip():
                raise primary_error

            detected_defs = self._count_step_definitions(recovered, language)
            mentioned_steps = self._count_step_mentions(recovered, plan)
            if detected_defs == 0 and mentioned_steps == 0:
                raise primary_error

            self._validate_generated_code(recovered, language, plan)
            log.info(
                f"  ✅ StepsAgent fallback relaxado gerou {len(recovered.splitlines())} linhas "
                f"({detected_defs} step defs detectados)"
            )
            return recovered

    def apply_correction(
        self,
        plan: ExecutionPlan,
        current_code: str,
        diffs: Optional[List[CodeDiff]] = None,
        search_replace_edits: Optional[List[SearchReplaceEdit]] = None,
        strict: bool = False,
        return_summary: bool = False,
    ) -> str | Tuple[str, dict]:
        if diffs and search_replace_edits:
            raise ValueError("Forneça apenas um tipo de patch por chamada (diffs OU search_replace_edits)")

        if search_replace_edits is not None:
            applicator = SearchReplaceApplicator(current_code, strict=strict)
            updated_code = applicator.apply_all(search_replace_edits)
            summary = applicator.get_summary()
        else:
            applicator = DiffApplicator(current_code, strict=strict, language=plan.language)
            updated_code = applicator.apply_all(diffs or [])
            summary = applicator.get_diff_summary()

        if return_summary:
            return updated_code, summary
        return updated_code

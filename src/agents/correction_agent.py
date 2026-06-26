"""
CorrectionAgent — Correção e revisão de qualidade de step definitions.

Responsabilidades:
- Receber código gerado + log de erro Docker + ErrorHistory completo
- Analisar estruturalmente o erro (ErrorAnalysis)
- Usar o histórico COMPLETO de tentativas anteriores para não repetir erros
- Corrigir o código de forma cirúrgica e completa
- Retornar o arquivo corrigido

O CorrectionAgent NÃO gera do zero — sempre parte do código existente e corrige.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, List, Optional

from pydantic import BaseModel, Field as PydanticField


class _DiffItemSchema(BaseModel):
    operation: str = PydanticField(description="replace | insert | delete | append")
    old_code: Optional[str] = PydanticField(default=None, description="exact code to find (null for insert/append)")
    new_code: Optional[str] = PydanticField(default=None, description="replacement code (null for delete)")
    reason: str = PydanticField(default="", description="brief explanation of the change")
    context_before: Optional[str] = PydanticField(default=None)
    context_after: Optional[str] = PydanticField(default=None)
    line_number: Optional[int] = PydanticField(default=None)


class _DiffListSchema(BaseModel):
    diffs: List[_DiffItemSchema] = PydanticField(description="list of surgical code patches")


class _SearchReplaceItemSchema(BaseModel):
    search: str = PydanticField(description="exact code snippet to find in the current file (must exist verbatim)")
    replace: str = PydanticField(description="replacement code (empty string to delete the search block)")
    reason: str = PydanticField(default="", description="brief explanation of the change")


class _SearchReplaceListSchema(BaseModel):
    edits: List[_SearchReplaceItemSchema] = PydanticField(description="list of search/replace patches to apply")

from src.agents.base_agent import BaseAgent
from src.agents.planning_agent import ExecutionPlan
from src.agents.project_tools import (
    assertion_plan_tool,
    error_classification_tool,
    focal_context_tool,
    get_correction_tools,
    language_guard_tool,
    patch_scope_tool,
    project_step_examples_tool,
    select_correction_tool_names,
    step_coverage_tool,
)
from src.core.diff_system import CodeDiff, DiffOperation, SearchReplaceEdit, compute_similarity
from src.core.error_analysis import ErrorAnalysis, ErrorHistory
from src.core.step_coverage import compute_step_coverage
from src.utils.code_extractor import (
    contains_generation_artifacts,
    extract_code,
    is_conversational_response,
    sanitize_code_artifacts,
)
from src.utils.java_targeting import infer_java_package_from_target_file
from src.utils.logger import log


_CONTEXT_REQUEST_MARKERS = (
    "please provide",
    "please paste",
    "paste the",
    "provide the failing",
    "provide the broken",
    "need the failing code",
    "need the broken file",
    "i don't have the broken file",
    "i don't have the broken",
    "i need the failing code",
    "send the file",
    "share the file",
    "cole o arquivo",
    "forneça o arquivo",
    "preciso do arquivo",
    "preciso do log",
)

def _build_fault_analysis_block(fault_analysis: Optional[dict]) -> str:
    """Serializa fault_analysis em bloco de texto para inserção em prompts de correção."""
    if not fault_analysis:
        return ""
    failing = fault_analysis.get("failing_steps") or []
    snippets = fault_analysis.get("step_snippets") or {}
    patterns = fault_analysis.get("error_patterns") or []
    if not (failing or patterns):
        return ""
    lines = ["\nFault localization (focus corrections on these step implementations):"]
    for step in failing[:6]:
        lines.append(f"  - {step}")
        snip = snippets.get(step, "")
        if snip:
            lines.append(f"    Current implementation:\n    {snip[:200]}")
    if patterns:
        lines.append(f"  Error patterns: {', '.join(patterns[:4])}")
    return "\n".join(lines) + "\n"


_SYSTEM_PROMPT_TEMPLATE = """\
You fix one broken {language} Cucumber step-definition file.

Rules:
- Preserve working code when possible
- Fix syntax first, then step-matching/runtime issues
- Return the complete corrected file
- Return raw code only, with no markdown fences and no code markers
- No placeholders, no TODO, no pending/undefined stubs
- Use only libraries available in the project
- Do not explain the code
"""

_DIFF_SYSTEM_PROMPT_TEMPLATE = """\
Generate structured JSON patches for broken {language} Cucumber step-definition code.

Output: valid JSON array only. Each item must contain:
- operation: "replace" | "insert" | "delete" | "append"
- old_code: exact code to find (null for insert/append)
- new_code: replacement code (null for delete)
- reason: brief explanation
- context_before: optional line before match
- context_after: optional line after match

Rules:
- Keep edits minimal and surgical
- Preserve working code
- Keep output in valid {language}
- No full-file rewrite inside a diff
- For final-newline/layout-only fixes, an append diff with new_code "\\n" is allowed
- No markdown, no prose, no trailing commas
"""

_SEARCH_REPLACE_SYSTEM_PROMPT_TEMPLATE = """\
Produce only SEARCH/REPLACE edits for a {language} Cucumber step-definition file.

Return one or more blocks exactly in this format:
<<<<<<< SEARCH
exact old code snippet
=======
new replacement code snippet
>>>>>>> REPLACE

CRITICAL — EXACT MATCH REQUIRED:
- The SEARCH block must be a byte-for-byte copy of existing code in the file.
- Copy including all indentation, spaces, semicolons, quotes, and newlines exactly as they appear.
- Even a single extra space or missing semicolon will cause the patch to fail silently.
- If unsure, quote a smaller, unambiguous portion (1-5 lines) rather than a large block.
- Do NOT paraphrase, reformat, or abbreviate the SEARCH content.

Rules:
- SEARCH must match the current file verbatim
- REPLACE must be valid {language}
- Prefer the smallest edit that fixes the failure
- No prose, no markdown, no extra text outside the SEARCH/REPLACE blocks
- If no fix is possible, return an empty string
"""


class CorrectionAgent(BaseAgent):
    """
    Agente de correção e revisão de qualidade.

    Usa o histórico completo de erros para aprender com tentativas anteriores
    e evitar ciclos de correção que não avançam.
    
    Suporta dois modos:
    - analyze_and_diff(): Retorna lista de diffs (mudanças cirúrgicas) - NOVO
    - correct(): Retorna código completo corrigido - LEGADO (fallback)
    """

    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None, use_diffs: bool = True, use_memory: bool = True):
        # System prompt genérico - será substituído por versão específica da linguagem nos métodos
        super().__init__(
            llm, 
            tools=get_correction_tools(), 
            system_prompt="You are an expert in correcting BDD test code with Cucumber.", 
            timeout_seconds=timeout_seconds,
            use_memory=use_memory  # NOVO: Habilita memória por padrão
        )
        self.use_diffs = use_diffs

    @staticmethod
    def _normalize_language(plan: ExecutionPlan) -> str:
        language = (plan.language or "unknown").lower()
        if language == "nodejs":
            return "typescript" if plan.file_extension == ".ts" else "javascript"
        return language

    def _supports_json_mode(self) -> bool:
        caps = getattr(self.llm, "_brin_capabilities", None)
        if caps is None:
            return True
        return bool(getattr(caps, "supports_json_mode", False))

    def _invoke_stateless(self, system_prompt: str, prompt: str) -> str:
        """
        Invoca o LLM diretamente para correção (sem loop ReAct).

        O contexto de tools já foi injetado no prompt por _build_tool_insights de forma
        determinística. Redirecionar para o agente ReAct apenas adicionaria latência e
        custo de tokens com chamadas redundantes às mesmas tools.
        """
        if getattr(self, "use_memory", False) and getattr(self, "memory", None) is not None:
            log.debug(
                "  🧠 CorrectionAgent: resetando contexto conversacional efêmero; "
                "histórico de erros está embutido no prompt."
            )
            self.clear_memory(
                reason="stateless_correction_invoke",
                emit_log=False,
                reset_thread_id=False,
            )
        from langchain_core.messages import HumanMessage, SystemMessage
        raw = self._invoke_llm_messages([
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt),
        ])
        content = raw.content if hasattr(raw, "content") else str(raw)
        if content is None:
            return ""
        if isinstance(content, list):
            content = " ".join(str(p) for p in content)
        return str(content)

    def _generate_reflection(
        self, error_log: str, error_history: "ErrorHistory", language: str
    ) -> str:
        """
        Gera reflexão verbal sobre falhas anteriores (padrão Reflexion — Shinn et al. 2023).
        Analisa o padrão de erros e produz hipóteses sobre a causa raiz, guiando a próxima
        tentativa com insight direcionado. Chamada direta ao LLM, sem ReAct.
        """
        if error_history.attempt_count < 1:
            return ""
        history_summary = error_history.format_deduplicated_summary(max_chars=600)
        reflection_prompt = f"""\
Analyze this series of failed {language} BDD step definition attempts and identify the root cause.

Previous attempt history:
{history_summary}

Current error:
{error_log[:600]}

In 2-3 sentences only:
1. Identify the recurring root cause pattern across all attempts (not just symptoms)
2. State one concrete thing the next attempt must avoid
3. Suggest one specific corrective approach

Plain text only. No markdown. No code."""
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            raw = self._invoke_llm_messages([
                SystemMessage(
                    content=(
                        "You identify root cause patterns in code generation failures. "
                        "Return only a concise plain-text analysis — no code, no markdown."
                    )
                ),
                HumanMessage(content=reflection_prompt),
            ])
            content = raw.content if hasattr(raw, "content") else str(raw)
            if isinstance(content, list):
                content = " ".join(str(p) for p in content)
            if content and len(str(content).strip()) > 20:
                return str(content).strip()
        except Exception as exc:
            log.debug(f"  🪞 Reflexion falhou, continuando sem: {exc}")
        return ""

    def _invoke_diff_llm(self, system_prompt: str, prompt: str) -> str:
        """Invoca o LLM para geração de diffs e retorna texto bruto."""
        return self._invoke_stateless(system_prompt, prompt)

    def _invoke_structured_diffs(
        self, system_prompt: str, prompt: str
    ) -> Optional[List[CodeDiff]]:
        """
        Tenta gerar diffs via with_structured_output (Pydantic).
        Retorna None se o modelo não suportar ou se falhar silenciosamente,
        permitindo fallback ao parsing textual.
        """
        if not self._supports_json_mode():
            return None
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            structured_llm = self.llm.with_structured_output(_DiffListSchema)
            result = structured_llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt),
            ])
            if not isinstance(result, _DiffListSchema) or not result.diffs:
                return None
            diffs: List[CodeDiff] = []
            for item in result.diffs:
                try:
                    diff = CodeDiff(
                        operation=DiffOperation(item.operation),
                        old_code=item.old_code,
                        new_code=item.new_code,
                        reason=item.reason or "",
                        context_before=item.context_before,
                        context_after=item.context_after,
                        line_number=item.line_number,
                    )
                    diff.validate()
                    diffs.append(diff)
                except Exception:
                    continue
            return diffs if diffs else None
        except Exception as exc:
            log.debug(f"  🔍 with_structured_output falhou, usando text parsing: {exc}")
            return None

    def _invoke_structured_search_replace(
        self, system_prompt: str, prompt: str
    ) -> Optional[List[SearchReplaceEdit]]:
        """
        Tenta gerar SEARCH/REPLACE via with_structured_output (Pydantic).
        Retorna None se o modelo não suportar ou falhar, permitindo fallback ao parsing textual.
        """
        if not self._supports_json_mode():
            return None
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            structured_llm = self.llm.with_structured_output(_SearchReplaceListSchema)
            result = structured_llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt),
            ])
            if not isinstance(result, _SearchReplaceListSchema) or not result.edits:
                return None
            edits: List[SearchReplaceEdit] = []
            for item in result.edits:
                try:
                    edit = SearchReplaceEdit(
                        search=item.search,
                        replace=item.replace,
                        reason=item.reason or "structured_output",
                    )
                    edit.validate()
                    edits.append(edit)
                except Exception:
                    continue
            return edits if edits else None
        except Exception as exc:
            log.debug(f"  🔍 with_structured_output (search_replace) falhou, usando text parsing: {exc}")
            return None

    @staticmethod
    def _extract_error_line_hint(error_log: str) -> Optional[int]:
        if not error_log:
            return None
        match = re.search(r"(?:line|linha)\s+(\d+)", error_log, re.IGNORECASE)
        if not match:
            match = re.search(r":(\d+):\d+", error_log)
        if not match:
            return None
        try:
            return int(match.group(1))
        except (TypeError, ValueError):
            return None

    def _build_current_file_block(
        self,
        current_code: str,
        error_log: str,
        *,
        max_chars: int = 7000,
        excerpt_radius: int = 25,
    ) -> str:
        code = (current_code or "").strip()
        if not code:
            return "Current file: <empty>"

        lines = code.splitlines()
        header = (
            f"Current file stats: {len(lines)} lines / {len(code)} chars.\n"
            "This is the authoritative file content. Do not ask for it again."
        )
        if len(code) <= max_chars:
            return f"{header}\n\n{code}"

        line_hint = self._extract_error_line_hint(error_log)
        excerpts: List[str] = []
        if line_hint is not None:
            idx = max(1, min(line_hint, len(lines))) - 1
            start = max(0, idx - excerpt_radius)
            end = min(len(lines), idx + excerpt_radius + 1)
            excerpts.append(
                f"Focused excerpt around line {line_hint}:\n"
                + "\n".join(lines[start:end])
            )

        head = "\n".join(lines[: min(len(lines), 18)])
        tail = "\n".join(lines[max(0, len(lines) - 18):])
        excerpts.append(f"File head:\n{head}")
        if tail != head:
            excerpts.append(f"File tail:\n{tail}")
        return f"{header}\n\n" + "\n\n".join(excerpts)

    @staticmethod
    def _build_error_log_block(error_log: str, *, max_chars: int = 1800) -> str:
        if not error_log:
            return "Recent error log: <empty>"
        compact = re.sub(r"\n{3,}", "\n\n", error_log.strip())
        return (
            "Recent error log excerpt (authoritative; do not ask for more logs):\n"
            + compact[-max_chars:]
        )

    @staticmethod
    def _build_target_file_context(plan: ExecutionPlan, language: str) -> str:
        target_file = getattr(plan, "target_file", "") or ""
        if not target_file:
            return ""

        lines = [f"Target file: {target_file}"]
        if language == "java":
            lines.append(f"Required public class name: {Path(target_file).stem}")
            package_name = infer_java_package_from_target_file(target_file)
            if package_name:
                lines.append(f"Required package declaration: package {package_name};")
        return "\n".join(lines)

    @staticmethod
    def _build_forbidden_modules_block(
        error_history: ErrorHistory,
        analysis: ErrorAnalysis,
    ) -> str:
        modules: List[str] = []
        history_modules = getattr(error_history, "all_missing_modules", []) or []
        for raw in [*history_modules, *analysis.missing_modules]:
            module = (raw or "").strip()
            if module and module not in modules:
                modules.append(module)
        if not modules:
            return ""

        lines = ["Forbidden modules/packages from prior failures (must not appear again):"]
        lines.extend(f"- `{module}`" for module in modules[:12])
        return "\n".join(lines)

    @staticmethod
    def _build_category_guidance(analysis: ErrorAnalysis, language: str, error_log: str = "") -> str:
        category = (analysis.primary_category or "").lower()
        if not category:
            return ""

        lines = ["Category-specific correction recipe:"]
        if category == "rubocop_lint":
            lines.extend([
                "- This is a Ruby lint/style blocker; fix formatting first without changing behavior.",
                "- Keep `# frozen_string_literal: true` as the first line and leave one blank line after it.",
                "- Ensure exactly one final newline and no extra blank lines at EOF.",
                "- Break long Ruby lines instead of suppressing RuboCop.",
            ])
        elif category == "qavajs_data_table":
            lines.extend([
                "- This is a qavajs/Cucumber data table API issue.",
                "- Use the data table argument passed into the step, not `memory.table`.",
                "- Use `dataTable.hashes()` for header-based rows or `dataTable.raw()` for raw matrix rows.",
                "- Do not invent row object shapes unless the table API returns them.",
            ])
        elif category == "java_missing_symbol":
            lines.extend([
                "- This is a Java missing symbol error; do not guess method names.",
                "- Use only methods visible in the provided system code/context.",
                "- If a getter failed before, remove it or replace it with a verified project API.",
            ])
        elif category.startswith("java_"):
            lines.extend([
                "- This is a Java compile/API mismatch.",
                "- Keep the target package and public class name unchanged.",
                "- Do not create helper methods named `wait`, `notify`, `notifyAll`, or `getClass`.",
                "- Match constructors and domain types from the project instead of guessing Selenium/JUnit versions.",
            ])
        elif category in {"missing_module", "java_missing_package", "ruby_missing_gem"}:
            lines.extend([
                "- This is an unavailable dependency/import issue.",
                "- Remove the invalid import/require and use only files/dependencies proven by project context.",
                "- Before adding a relative import, make sure that path exists in the snapshot.",
            ])
        elif category in {"ruby_name_error", "ruby_method_error"}:
            lines.extend([
                "- This is a Ruby scope/helper issue.",
                "- Do not paste or edit support hooks inside the target step file unless that code already exists there.",
                "- Prefer existing World/support helpers and instance variables established by prior steps.",
            ])
        elif category in {"node_assertion_error", "assertion_error", "rspec_expectation"}:
            lines.extend([
                "- The step executed but asserted the wrong state/output.",
                "- Fix the observed data extraction/assertion rather than broadening the matcher to always pass.",
                "- Preserve meaningful checks from the scenario.",
            ])
        elif "timeout" in category:
            lines.extend([
                "- Treat the timeout as possibly code-induced.",
                "- Avoid starting long-lived servers repeatedly inside step bodies.",
                "- Add cleanup/await lifecycle only if the existing project pattern supports it.",
            ])

        if "features/support/" in (error_log or "") or "features\\support\\" in (error_log or ""):
            lines.append(
                "- The log mentions a support file; if the target file cannot own that fix, avoid fake target-file helpers that only mask the support failure."
            )

        return "\n".join(lines)

    def _build_plan_guidance(self, plan: ExecutionPlan) -> str:
        sections: List[str] = []
        strategy = self._compact_prompt_block(getattr(plan, "strategy", ""), 700)
        warnings = [
            self._compact_prompt_block(warning, 220)
            for warning in (getattr(plan, "warnings", []) or [])[:3]
        ]
        project_knowledge = getattr(plan, "project_knowledge", None)
        project_knowledge_block = self._compact_prompt_block(
            project_knowledge.to_context_string(max_chars=1200) if project_knowledge else "",
            1200,
        )
        codebase_context = self._compact_prompt_block(getattr(plan, "codebase_context", ""), 2200)

        if strategy:
            sections.append(f"Planning strategy:\n{strategy}")
        if warnings:
            sections.append("Project-specific warnings:")
            sections.extend(f"- {warning}" for warning in warnings if warning)
        if project_knowledge_block:
            sections.append(f"Project knowledge:\n{project_knowledge_block}")
        if codebase_context:
            sections.append(f"Relevant local code examples:\n{codebase_context}")

        return "\n".join(sections)

    @staticmethod
    def _response_requests_more_context(response: str) -> bool:
        if not response:
            return False
        lowered = response.strip().lower()
        if len(lowered) > 1800:
            lowered = lowered[:1800]
        return any(marker in lowered for marker in _CONTEXT_REQUEST_MARKERS)

    def _build_tool_insights(self, plan: ExecutionPlan, current_code: str, error_log: str) -> str:
        sections = ["## Tool insights (selected deterministically for correction)"]
        language = self._normalize_language(plan)
        system_code_summary = getattr(plan, "system_code_summary", None)
        feature_content = getattr(plan, "feature_content", None)
        snapshot_path = getattr(plan, "snapshot_path", "")
        target_file = getattr(plan, "target_file", "")
        selected_tool_names = select_correction_tool_names(
            expected_steps=plan.steps_to_implement,
            current_code=current_code,
            error_log=error_log,
            system_code_summary=system_code_summary,
            language=language,
        )
        if "error_classification_tool" in selected_tool_names:
            try:
                sections.append(
                    "error_classification_tool="
                    + self._compact_prompt_block(
                        self.invoke_registered_tool(
                            error_classification_tool,
                            {"error_log": error_log},
                        ),
                        500,
                    )
                )
            except Exception:
                pass
        if "patch_scope_tool" in selected_tool_names:
            try:
                sections.append(
                    "patch_scope_tool="
                    + self._compact_prompt_block(
                        self.invoke_registered_tool(
                            patch_scope_tool,
                            {"current_code": current_code, "error_log": error_log, "radius_lines": 25}
                        ),
                        900,
                    )
                )
            except Exception:
                pass
        if "step_coverage_tool" in selected_tool_names:
            try:
                sections.append(
                    "step_coverage_tool="
                    + self._compact_prompt_block(
                        self.invoke_registered_tool(
                            step_coverage_tool,
                            {
                                "expected_steps": plan.steps_to_implement,
                                "code": current_code,
                                "language": language,
                            }
                        ),
                        900,
                    )
                )
            except Exception:
                pass
        if "project_step_examples_tool" in selected_tool_names and plan.steps_to_implement:
            try:
                sections.append(
                    "project_step_examples_tool="
                    + self._compact_prompt_block(
                        self.invoke_registered_tool(
                            project_step_examples_tool,
                            {
                                "repo_path": snapshot_path,
                                "target_file": target_file,
                                "language": language,
                                "feature_content": feature_content,
                                "scenario_name": plan.scenario_name,
                                "max_examples": 4,
                            }
                        ),
                        900,
                    )
                )
            except Exception:
                pass
        if "focal_context_tool" in selected_tool_names:
            try:
                sections.append(
                    "focal_context_tool="
                    + self._compact_prompt_block(
                        self.invoke_registered_tool(
                            focal_context_tool,
                            {
                                "feature_content": feature_content,
                                "scenario_name": plan.scenario_name,
                                "system_code_summary": system_code_summary,
                                "max_snippets": 10,
                                "repo_path": snapshot_path,
                                "target_file": target_file,
                            }
                        ),
                        700,
                    )
                )
            except Exception:
                pass
        if "assertion_plan_tool" in selected_tool_names:
            try:
                sections.append(
                    "assertion_plan_tool="
                    + self._compact_prompt_block(
                        self.invoke_registered_tool(
                            assertion_plan_tool,
                            {
                                "steps": plan.steps_to_implement,
                                "language": language,
                                "assertion_library": plan.project_knowledge.assertion_library if plan.project_knowledge else "",
                            }
                        ),
                        700,
                    )
                )
            except Exception:
                pass
        if "language_guard_tool" in selected_tool_names:
            try:
                sections.append(
                    "language_guard_tool="
                    + self._compact_prompt_block(
                        self.invoke_registered_tool(
                            language_guard_tool,
                            {"code": current_code[:4000], "expected_language": language}
                        ),
                        500,
                    )
                )
            except Exception:
                pass
        if len(sections) == 1:
            return ""
        return "\n".join(sections)

    def _validate_step_definition_completeness(self, plan: ExecutionPlan, code: str) -> None:
        language = self._normalize_language(plan)
        coverage = compute_step_coverage(plan.steps_to_implement or [], code or "", language)
        expected = int(coverage.get("expected_steps", 0) or 0)
        covered = int(coverage.get("covered_steps", 0) or 0)
        ambiguous = int(coverage.get("ambiguous_step_count", 0) or 0)

        if expected <= 0:
            return
        if covered != expected:
            raise ValueError(
                "correção reduziu a cobertura dos steps esperados "
                f"(cobertos={covered}/{expected})"
            )
        if ambiguous:
            raise ValueError(
                "correção gerou step definitions ambíguas "
                f"({ambiguous} step(s) com múltiplos matches)"
            )

    def _compact_prompt_block(self, text: Optional[str], max_chars: int) -> str:
        if not text:
            return ""
        compact = re.sub(r"\n{3,}", "\n\n", str(text).strip())
        return compact[:max_chars]

    def analyze_and_diff(
        self,
        plan: ExecutionPlan,
        current_code: str,
        error_log: str,
        error_history: ErrorHistory,
        rag_context: Optional[str] = None,
        fault_analysis: Optional[dict] = None,
    ) -> List[CodeDiff]:
        """
        Analisa o erro e retorna lista de diffs (mudanças cirúrgicas).
        
        Este é o NOVO modo otimizado que gera apenas as mudanças necessárias
        ao invés de regenerar o arquivo completo.
        
        Args:
            plan:          ExecutionPlan com contexto do projeto
            current_code:  Código que falhou
            error_log:     Log completo do Docker
            error_history: Histórico de todas as tentativas
            rag_context:   Contexto opcional do RAG com exemplos similares
            
        Returns:
            Lista de CodeDiff com as correções necessárias
            
        Raises:
            ValueError: Se não conseguir gerar diffs válidos
        """
        log.info(f"  🔧 CorrectionAgent: analisando e gerando diffs (tentativa {error_history.attempt_count + 1})...")
        
        # Análise estruturada do erro
        analysis = ErrorAnalysis(error_log)
        log.info(f"  🔎 Categoria do erro: {analysis.primary_category or 'desconhecida'}")
        if analysis.missing_modules:
            log.info(f"  🚫 Módulos inválidos: {analysis.missing_modules}")
        
        # CORRIGIDO: Usa a linguagem do plano
        language = self._normalize_language(plan)
        supports_json_mode = self._supports_json_mode()
        steps_list = "\n".join(f"  - {s}" for s in plan.steps_to_implement)
        error_struct = analysis.format_for_prompt()

        history_ctx = error_history.format_deduplicated_summary(max_chars=500)
        target_context = self._build_target_file_context(plan, language)
        plan_guidance = self._build_plan_guidance(plan)
        forbidden_modules_block = self._build_forbidden_modules_block(error_history, analysis)
        category_guidance = self._build_category_guidance(analysis, language, error_log)
        plan_summary = "\n".join(filter(None, [
            f"Scenario: {plan.scenario_name}",
            f"Language: {language}",
            target_context,
            plan_guidance,
            self._compact_prompt_block(plan.lang_context, 500),
            self._compact_prompt_block(plan.deps_context, 800),
        ]))
        current_file_block = self._build_current_file_block(current_code, error_log)
        error_log_block = self._build_error_log_block(error_log, max_chars=1500)
        tool_insights = self._build_tool_insights(plan, current_code, error_log)
        rag_section = (rag_context or "").strip()
        rag_block = f"\nReference fixes:\n{rag_section}\n" if rag_section else ""
        feature_block = (
            f"\nFeature file (complete):\n{plan.feature_content}\n"
            if getattr(plan, "feature_content", None)
            else ""
        )
        system_code_block = (
            f"\nSystem code context:\n{plan.system_code_summary}\n"
            if getattr(plan, "system_code_summary", None) and plan.system_code_summary != "_Nenhum arquivo de sistema_"
            else ""
        )
        
        compact_guardrails = ""
        if not supports_json_mode:
            compact_guardrails = """
7. MAX 2 diffs per response
8. Keep each old_code/new_code field under 220 chars
9. Avoid long blocks — prefer SEARCH/REPLACE in the pipeline for larger changes
"""

        fault_block = _build_fault_analysis_block(fault_analysis)
        prompt = f"""\
{plan_summary}

Exact step patterns:
{steps_list}

Current failing file:
{current_file_block}

        {error_struct}

        {forbidden_modules_block}

        {category_guidance}

        {error_log_block}

Attempt history summary:
{history_ctx}
{fault_block}
{feature_block}
{system_code_block}
{tool_insights}
{rag_block}

Task:
Generate a JSON array of minimal diffs that fixes the failure.
All required context is already provided above.
Never ask for the file, the error log, versions, or more context.
If you ask for more context, your response will be discarded.
All corrections must stay in {language}.

Rules:
1. Do not rewrite the entire file in a single diff
2. Preserve code that is already valid
3. Use only available dependencies
4. Never reintroduce forbidden modules/packages listed above
5. For connection/runtime HTTP failures, prefer existing project HTTP clients or base URL helpers over hardcoded localhost ports
{compact_guardrails}

Return ONLY the JSON array of diffs. No markdown, no extra prose.
"""
        
        diff_system_prompt = _DIFF_SYSTEM_PROMPT_TEMPLATE.format(
            language=language,
        )

        # Caminho preferencial: structured output (Pydantic) — elimina parsing frágil.
        # Só disponível quando o modelo suporta JSON mode / function calling.
        structured_diffs = self._invoke_structured_diffs(diff_system_prompt, prompt)
        if structured_diffs is not None:
            log.info(f"  📋 Gerados {len(structured_diffs)} diffs (structured output)")
            for i, diff in enumerate(structured_diffs, 1):
                log.info(f"    {i}. [{diff.operation.value}] {diff.reason[:60]}")
            return structured_diffs

        artifact_id = self.record_prompt_artifact(
            kind="correction_json_diff",
            system_prompt=diff_system_prompt,
            user_prompt=prompt,
            metadata={
                "language": language,
                "scenario_name": plan.scenario_name,
                "strategy": getattr(plan, "strategy", ""),
                "mode": "full_prompt",
                "current_code_lines": len(current_code.splitlines()),
                "current_code_chars": len(current_code),
                "error_log_chars": len(error_log or ""),
                "error_history_attempts": error_history.attempt_count,
            },
        )
        response_text = self._invoke_diff_llm(diff_system_prompt, prompt)
        self.record_prompt_response(artifact_id, response_text)
        log.debug(f"  🔍 RAW LLM response (primeiros 500 chars): {response_text[:500]}")

        parse_error: Optional[Exception] = None
        if self._response_requests_more_context(response_text):
            parse_error = ValueError("Modelo solicitou contexto já fornecido")
            log.warning("  ⚠️  Modelo pediu mais contexto mesmo com arquivo/log já incluídos.")
        else:
            try:
                diffs = self._parse_diffs_from_response(response_text)
                log.info(f"  📋 Gerados {len(diffs)} diffs para aplicar")

                for i, diff in enumerate(diffs, 1):
                    log.info(f"    {i}. [{diff.operation.value}] {diff.reason[:60]}")

                return diffs
            except Exception as e:
                parse_error = e
                log.error(f"  ❌ Erro ao parsear diffs: {e}")
                log.warning(f"  Response recebida: {response_text[:1000]}")

        if not supports_json_mode:
            raise ValueError(
                f"Modelo sem JSON mode retornou diff inválido; fallback para outra estratégia: {parse_error}"
            )
        log.warning("  🔄 Retry: regenerando diffs em modo compacto anti-truncation...")

        compact_file_block = self._build_current_file_block(
            current_code,
            error_log,
            max_chars=2600,
            excerpt_radius=18,
        )
        compact_prompt = f"""\
JSON FAILURE DETECTED. Your previous response was invalid/truncated JSON.
The full file and log are already provided below. Do NOT ask for them again.

Return a NEW valid JSON array of diffs for this {language} code.

HARD CONSTRAINTS (must follow):
1) Return MAX 2 diffs
2) Each "old_code" and "new_code" MUST be <= 240 chars
3) Use escaped newlines (\\n) inside JSON strings; never break a string mid-line
4) Do NOT include full-file rewrites inside a diff
5) Prefer surgical changes (replace/delete single lines or tiny blocks)
6) Output raw JSON array only (no markdown, no explanations)

Project:
{plan_summary}

Steps:
{steps_list}

Current code ({language}):
{compact_file_block}

Error summary:
{error_struct}

{forbidden_modules_block}

Recent log excerpt:
{self._build_error_log_block(error_log, max_chars=1000)}
"""
        retry_artifact_id = self.record_prompt_artifact(
            kind="correction_json_diff",
            system_prompt=diff_system_prompt,
            user_prompt=compact_prompt,
            metadata={
                "language": language,
                "scenario_name": plan.scenario_name,
                "strategy": getattr(plan, "strategy", ""),
                "mode": "compact_retry",
                "current_code_lines": len(current_code.splitlines()),
                "current_code_chars": len(current_code),
                "error_log_chars": len(error_log or ""),
                "error_history_attempts": error_history.attempt_count,
            },
        )
        retry_response = self._invoke_diff_llm(diff_system_prompt, compact_prompt)
        self.record_prompt_response(retry_artifact_id, retry_response)
        log.debug(f"  🔍 RAW LLM retry (primeiros 500 chars): {retry_response[:500]}")

        if self._response_requests_more_context(retry_response):
            raise ValueError("Modelo continuou solicitando contexto já fornecido")

        try:
            diffs = self._parse_diffs_from_response(retry_response)
            log.info(f"  ✅ Retry gerou {len(diffs)} diff(s) válidos")
            for i, diff in enumerate(diffs, 1):
                log.info(f"    {i}. [{diff.operation.value}] {diff.reason[:60]}")
            return diffs
        except Exception as retry_error:
            log.error(f"  ❌ Retry também falhou ao parsear diffs: {retry_error}")
            log.warning(f"  Retry response recebida: {retry_response[:1000]}")
            raise ValueError(f"Não foi possível gerar diffs válidos: {retry_error}")
    
    def _parse_diffs_from_response(self, response: str) -> List[CodeDiff]:
        """
        Parse da resposta LLM para extrair lista de CodeDiff.
        
        Trata casos onde o LLM retorna JSON dentro de markdown ou com texto extra.
        Agora com recuperação de JSON parcial quando a resposta vem truncada.
        """
        original_response = response
        
        # Remove markdown code blocks se houver
        response = re.sub(r"```json\s*", "", response)
        response = re.sub(r"```\s*", "", response)
        response = response.strip()
        
        # Tenta isolar o bloco JSON principal (evita texto extra antes/depois)
        start = response.find("[")
        if start != -1:
            end = response.rfind("]")
            response = response[start:end + 1] if end != -1 and end > start else response[start:]
        
        try:
            diffs_data = json.loads(response)
        except json.JSONDecodeError as e:
            log.warning(f"  ⚠️  Erro inicial de JSON: {e}")
            
            # Tenta limpar caracteres problemáticos para recuperar JSON mal-formado.
            # Nota: substituir \n reais por espaço é seguro; NÃO re-escapar as
            # sequências \n dentro de strings JSON pois isso as corromperia.
            cleaned = response.replace("\n", " ").replace("\t", " ")
            cleaned = re.sub(r'\s+', ' ', cleaned)
            cleaned = re.sub(r',\s*([}\]])', r'\1', cleaned)
            
            try:
                diffs_data = json.loads(cleaned)
                log.info("  ✓ JSON corrigido com sucesso após limpeza")
            except json.JSONDecodeError as e2:
                log.error(f"  ❌ JSON ainda inválido após limpeza: {e2}")
                # Última tentativa: recuperar objetos JSON válidos de resposta truncada
                recovered = self._recover_partial_diffs(original_response)
                if recovered:
                    log.warning(f"  ⚠️  JSON truncado detectado, recuperados {len(recovered)} diff(s) válidos")
                    diffs_data = recovered
                else:
                    log.error(f"  Response original (primeiros 500 chars): {original_response[:500]}")
                    raise ValueError(f"Resposta não é JSON válido: {e2}")
        
        if isinstance(diffs_data, dict):
            # Alguns modelos retornam objeto único em vez de array
            diffs_data = [diffs_data]
        
        if not isinstance(diffs_data, list):
            raise ValueError("Resposta JSON deve ser um array (ou objeto único)")
        
        # Converte para CodeDiff objects
        diffs = []
        for idx, item in enumerate(diffs_data):
            try:
                operation = DiffOperation(item.get("operation", "replace"))
                
                # Sanitiza old_code e new_code para evitar problemas
                old_code = item.get("old_code")
                new_code = item.get("new_code")
                if isinstance(old_code, str):
                    old_code = sanitize_code_artifacts(old_code)
                if isinstance(new_code, str):
                    new_code = sanitize_code_artifacts(new_code)
                if (
                    isinstance(old_code, str) and contains_generation_artifacts(old_code)
                ) or (
                    isinstance(new_code, str) and contains_generation_artifacts(new_code)
                ):
                    raise ValueError("diff contém artefatos de formatação inválidos")
                
                # Valida que códigos não estão truncados
                if old_code and len(old_code) > 1000:
                    log.warning(f"  ⚠️  Diff {idx+1}: old_code muito longo ({len(old_code)} chars), truncando...")
                    old_code = old_code[:1000]
                
                if new_code and len(new_code) > 1000:
                    log.warning(f"  ⚠️  Diff {idx+1}: new_code muito longo ({len(new_code)} chars), truncando...")
                    new_code = new_code[:1000]
                
                diff = CodeDiff(
                    operation=operation,
                    old_code=old_code,
                    new_code=new_code,
                    reason=item.get("reason", ""),
                    context_before=item.get("context_before"),
                    context_after=item.get("context_after"),
                    line_number=item.get("line_number"),
                )
                diff.validate()
                diffs.append(diff)
            except Exception as e:
                log.warning(f"  ⚠️  Diff {idx+1} inválido ignorado: {e} | Item: {item}")
                continue
        
        if not diffs:
            raise ValueError("Nenhum diff válido gerado")
        
        return diffs

    def _recover_partial_diffs(self, response: str) -> List[dict]:
        """
        Recupera diffs válidos de um array JSON truncado.
        
        Exemplo de entrada truncada:
        [
          {...},
          {
        """
        text = response.strip()
        if not text:
            return []
        
        # Normaliza para o conteúdo interno do array
        if text.startswith("["):
            text = text[1:]
        
        decoder = json.JSONDecoder()
        idx = 0
        recovered: List[dict] = []
        
        while idx < len(text):
            # Avança por separadores
            while idx < len(text) and text[idx] in " \r\n\t,":
                idx += 1
            
            if idx >= len(text):
                break
            
            if text[idx] == "]":
                break
            
            if text[idx] != "{":
                next_obj = text.find("{", idx)
                if next_obj == -1:
                    break
                idx = next_obj
            
            try:
                item, next_idx = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                # Se falhou no próximo item, mantemos os já recuperados
                break
            
            if isinstance(item, dict):
                recovered.append(item)
            idx = next_idx
        
        return recovered

    def analyze_and_search_replace(
        self,
        plan: ExecutionPlan,
        current_code: str,
        error_log: str,
        error_history: ErrorHistory,
        rag_context: Optional[str] = None,
        fault_analysis: Optional[dict] = None,
    ) -> List[SearchReplaceEdit]:
        """
        Gera patches determinísticos SEARCH/REPLACE (CAT+EDIT).
        """
        analysis = ErrorAnalysis(error_log)
        language = self._normalize_language(plan)
        steps_list = "\n".join(f"  - {s}" for s in plan.steps_to_implement)
        history_ctx = error_history.format_deduplicated_summary(max_chars=350)
        error_struct = analysis.format_for_prompt()
        current_file_block = self._build_current_file_block(current_code, error_log)
        error_log_block = self._build_error_log_block(error_log, max_chars=1200)
        tool_insights = self._build_tool_insights(plan, current_code, error_log)
        target_context = self._build_target_file_context(plan, language)
        plan_guidance = self._build_plan_guidance(plan)
        forbidden_modules_block = self._build_forbidden_modules_block(error_history, analysis)
        category_guidance = self._build_category_guidance(analysis, language, error_log)
        rag_section = (rag_context or "").strip()
        rag_block = f"\nReference fixes:\n{rag_section}\n" if rag_section else ""
        feature_block = (
            f"\nFeature file (complete):\n{plan.feature_content}\n"
            if getattr(plan, "feature_content", None)
            else ""
        )
        system_code_block = (
            f"\nSystem code context:\n{plan.system_code_summary}\n"
            if getattr(plan, "system_code_summary", None) and plan.system_code_summary != "_Nenhum arquivo de sistema_"
            else ""
        )

        fault_block = _build_fault_analysis_block(fault_analysis)
        prompt = f"""\
Scenario: {plan.scenario_name}
Language: {language}
{target_context}
{plan_guidance}

Exact step patterns:
{steps_list}

Current file (copy SEARCH blocks verbatim from here):
{current_file_block}

Structured error:
{error_struct}

{forbidden_modules_block}

{category_guidance}

{error_log_block}

Attempt history summary:
{history_ctx}
{fault_block}
{feature_block}
{system_code_block}
{tool_insights}
{rag_block}

Generate SEARCH/REPLACE patches only.
IMPORTANT: copy the SEARCH block text exactly from "Current file" above — do not rephrase or reformat.
All required context is already provided above. Never ask for the file or logs.
Use this order: first fix syntax blockers, then undefined/pending steps.
Never reintroduce forbidden modules/packages listed above.
For connection/runtime HTTP failures, prefer existing project HTTP clients or base URL helpers over hardcoded localhost ports.
Do not rewrite the full file.
"""

        system_prompt = _SEARCH_REPLACE_SYSTEM_PROMPT_TEMPLATE.format(language=language)
        artifact_id = self.record_prompt_artifact(
            kind="correction_search_replace",
            system_prompt=system_prompt,
            user_prompt=prompt,
            metadata={
                "language": language,
                "scenario_name": plan.scenario_name,
                "strategy": getattr(plan, "strategy", ""),
                "current_code_lines": len(current_code.splitlines()),
                "current_code_chars": len(current_code),
                "error_log_chars": len(error_log or ""),
                "error_history_attempts": error_history.attempt_count,
            },
        )
        # Primary: structured output (Pydantic) — no regex fragility
        structured_edits = self._invoke_structured_search_replace(system_prompt, prompt)
        if structured_edits is not None:
            self.record_prompt_response(artifact_id, f"[structured_output: {len(structured_edits)} edit(s)]")
            return structured_edits

        # Fallback: text parsing with hardened regex
        response_text = self._invoke_diff_llm(system_prompt, prompt)
        self.record_prompt_response(artifact_id, response_text)
        edits = self._parse_search_replace_from_response(response_text)
        if not edits:
            raise ValueError("Nenhum SEARCH/REPLACE válido gerado")
        return edits

    def _parse_search_replace_from_response(self, response: str) -> List[SearchReplaceEdit]:
        """Parse de blocos SEARCH/REPLACE com regex tolerante a variações de formato."""
        # Normalize line endings before matching
        normalized = (response or "").replace("\r\n", "\n").replace("\r", "\n")
        blocks = re.findall(
            r"<{7,}[ \t]*SEARCH[ \t]*\n([\s\S]*?)\n={7,}[ \t]*\n([\s\S]*?)\n>{7,}[ \t]*REPLACE[ \t]*",
            normalized,
            flags=re.IGNORECASE,
        )
        edits: List[SearchReplaceEdit] = []
        for search, replace in blocks:
            edit = SearchReplaceEdit(
                search=search.rstrip("\n"),
                replace=replace.rstrip("\n"),
                reason="llm_search_replace",
            )
            try:
                edit.validate()
            except Exception:
                continue
            edits.append(edit)
        return edits

    def correct(
        self,
        plan: ExecutionPlan,
        current_code: str,
        error_log: str,
        error_history: ErrorHistory,
        rag_context: Optional[str] = None,
        fault_analysis: Optional[dict] = None,
    ) -> str:
        """
        Corrige o código com base no erro atual e no histórico completo.

        Args:
            plan:          ExecutionPlan com contexto do projeto
            current_code:  Código que falhou (gerado na tentativa atual)
            error_log:     Log completo do Docker da tentativa atual
            error_history: Histórico COMPLETO de todas as tentativas anteriores
            rag_context:   Contexto opcional do RAG com exemplos similares

        Returns:
            Código corrigido (arquivo completo)
        """
        log.info(f"  🔧 CorrectionAgent: corrigindo (tentativa {error_history.attempt_count + 1})...")

        # Análise estruturada do erro atual
        analysis = ErrorAnalysis(error_log)
        log.info(f"  🔎 Categoria do erro: {analysis.primary_category or 'desconhecida'}")
        if analysis.missing_modules:
            log.info(f"  🚫 Módulos inválidos: {analysis.missing_modules}")

        # CORRIGIDO: Usa a linguagem do plano
        language = self._normalize_language(plan)
        steps_list   = "\n".join(f"  - {s}" for s in plan.steps_to_implement)
        error_struct = analysis.format_for_prompt()
        history_ctx  = error_history.format_deduplicated_summary(max_chars=600)
        target_context = self._build_target_file_context(plan, language)
        plan_guidance = self._build_plan_guidance(plan)
        forbidden_modules_block = self._build_forbidden_modules_block(error_history, analysis)
        category_guidance = self._build_category_guidance(analysis, language, error_log)

        plan_summary = "\n".join(filter(None, [
            f"Scenario: {plan.scenario_name}",
            f"Language: {language}",
            target_context,
            plan_guidance,
            self._compact_prompt_block(plan.lang_context, 500),
            self._compact_prompt_block(plan.deps_context, 800),
        ]))
        current_file_block = self._build_current_file_block(current_code, error_log)
        error_log_block = self._build_error_log_block(error_log, max_chars=1800)
        tool_insights = self._build_tool_insights(plan, current_code, error_log)

        # Reflexion (Shinn et al. 2023): a partir da 3ª tentativa há histórico suficiente para
        # padrões úteis; tentativas anteriores ainda não têm variância para análise de causa raiz.
        reflection_block = ""
        if error_history.attempt_count >= 2:
            _reflection = self._generate_reflection(error_log, error_history, language)
            if _reflection:
                log.info(f"  🪞 Reflexion ({language}): {_reflection[:80]}...")
                reflection_block = (
                    f"\nReflection on past failures (incorporate this insight into the fix):\n{_reflection}\n"
                )

        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(language=language)

        # Adicionar contexto RAG se disponível
        rag_section = (rag_context or "").strip()
        rag_block = f"\nReference fixes:\n{rag_section}\n" if rag_section else ""
        feature_block = (
            f"\nFeature file (complete):\n{plan.feature_content}\n"
            if getattr(plan, "feature_content", None)
            else ""
        )
        system_code_block = (
            f"\nSystem code context:\n{plan.system_code_summary}\n"
            if getattr(plan, "system_code_summary", None) and plan.system_code_summary != "_Nenhum arquivo de sistema_"
            else ""
        )

        fault_block = _build_fault_analysis_block(fault_analysis)
        prompt = f"""\
{plan_summary}

Exact step patterns that must remain implemented:
{steps_list}

Current failing file:
{current_file_block}

{error_struct}

{forbidden_modules_block}

{category_guidance}

{error_log_block}

Attempt history summary:
{history_ctx}
{reflection_block}
{fault_block}
{feature_block}
{system_code_block}
{tool_insights}
{rag_block}

Instructions:
- Fix the observed failure without deleting valid steps
- Keep the step text exactly aligned with the feature
- Remove invalid imports instead of inventing new packages
- Never reintroduce forbidden modules/packages listed above
- For connection/runtime HTTP failures, prefer existing project HTTP clients or base URL helpers over hardcoded localhost ports
- Prefer the smallest safe correction
- All required context is already included above
- Never ask for the file, the logs, versions, or extra context
- Return the complete corrected file as raw code only
- The output must remain valid {language}
"""

        corrected = ""
        for correction_try in range(1, 3):
            artifact_id = self.record_prompt_artifact(
                kind="correction_full_regeneration",
                system_prompt=system_prompt,
                user_prompt=prompt,
                metadata={
                    "language": language,
                    "scenario_name": plan.scenario_name,
                    "strategy": getattr(plan, "strategy", ""),
                    "correction_try": correction_try,
                    "current_code_lines": len(current_code.splitlines()),
                    "current_code_chars": len(current_code),
                    "error_log_chars": len(error_log or ""),
                    "error_history_attempts": error_history.attempt_count,
                },
            )
            raw = self._invoke_stateless(system_prompt, prompt)
            self.record_prompt_response(artifact_id, raw)
            log.debug(f"  🔍 RAW LLM response (primeiros 500 chars): {raw[:500]}")

            if self._response_requests_more_context(raw):
                prompt += (
                    "\n\nThe file and error log were already provided in the prompt. "
                    "Do NOT ask for them again. Return raw code only."
                )
                continue
            if is_conversational_response(raw):
                prompt += (
                    "\n\nYour previous reply was conversational and invalid. Return raw code only."
                )
                continue

            corrected = sanitize_code_artifacts(extract_code(raw))
            if not corrected:
                prompt += (
                    "\n\nNo code could be extracted from your previous reply. Return raw code only."
                )
                continue

            if len(corrected) < len(current_code) * 0.4:
                log.warning(
                    f"  ⚠️  Correção suspeita ({len(corrected)} chars vs {len(current_code)} original)"
                )
                prompt += "\n\nYour previous reply was too short or incomplete. Resend the complete file."
                corrected = ""
                continue
            if contains_generation_artifacts(corrected):
                prompt += (
                    "\n\nYour previous reply contained invalid markers or fences. Return raw code only."
                )
                corrected = ""
                continue
            try:
                self._validate_step_definition_completeness(plan, corrected)
            except ValueError as completeness_error:
                prompt += (
                    "\n\nYour previous reply collapsed or misaligned the step definitions. "
                    "Preserve exactly one executable step definition per expected pattern.\n"
                    f"Error: {completeness_error}"
                )
                corrected = ""
                continue
            break

        if not corrected:
            log.warning("  🔄 Tentando correção forçada...")
            corrected = self._force_full_correction(current_code, error_log, language)

        if not corrected or not corrected.strip():
            log.warning("  ⚠️  CorrectionAgent retornou código vazio — raising para o pipeline lidar.")
            raise ValueError("CorrectionAgent não conseguiu produzir código válido")

        if self._is_language_contaminated(corrected, language):
            raise ValueError(f"CorrectionAgent gerou código contaminado por outra linguagem ({language})")
        self._validate_step_definition_completeness(plan, corrected)

        log.info(f"  📄 Código corrigido: {len(corrected.splitlines())} linhas / {len(corrected)} chars")
        return corrected

    def _force_full_correction(self, current_code: str, error_log: str, language: str) -> str:
        """Prompt mínimo e direto — pede o arquivo completo de forma inequívoca."""
        error_summary = "\n".join(
            line for line in error_log.splitlines()
            if any(kw in line.lower() for kw in ("error", "fail", "not defined", "cannot find"))
        )[-1500:]
        current_file_block = self._build_current_file_block(current_code, error_log, max_chars=6000)

        prompt = f"""\
The {language} code below failed with this error:
---ERROR---
{error_summary}
---END OF ERROR---

FAILING FILE ({language}):
{current_file_block}

TASK: Rewrite the COMPLETE and FUNCTIONAL file with the correction applied.
Requirements:
- Output the FULL file with ALL step definitions
- Fix the error while maintaining all logic
- All necessary context is already included above; do NOT ask for more context
- Return raw code only, with no markdown fences and no code markers
- NO explanations outside the code
- NO Portuguese text
- CRITICAL: The code MUST be in {language} - DO NOT switch to any other language

Start your response with the first {language} statement (import/require/package/etc):
"""
        
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(language=language)
        artifact_id = self.record_prompt_artifact(
            kind="correction_force_full",
            system_prompt=system_prompt,
            user_prompt=prompt,
            metadata={
                "language": language,
                "mode": "force_full_correction",
            },
        )
        raw = self.invoke_with_optional_tools(prompt, system_prompt=system_prompt)
        if not isinstance(raw, str):
            raw = str(raw) if raw is not None else ""
        self.record_prompt_response(artifact_id, raw)
        log.debug(f"  🔍 RAW force_correction response (primeiros 500 chars): {raw[:500]}")
        if is_conversational_response(raw):
            return ""
        extracted = extract_code(raw)
        log.debug(f"  📤 Extracted code: {len(extracted)} chars, {len(extracted.splitlines())} linhas")
        
        # Validação: o código deve ter pelo menos alguns imports/declarações
        if extracted and len(extracted) > 50:
            # Palavras-chave por linguagem
            keywords_by_lang = {
                "ruby": ["require", "def", "Given", "When", "Then", "end", "class", "module"],
                "typescript": ["import", "const", "let", "function", "Given", "When", "Then", "class", "interface"],
                "javascript": ["import", "require", "const", "let", "var", "function", "Given", "When", "Then", "class"],
                "java": ["import", "class", "public", "private", "void", "Given", "When", "Then", "@"],
            }
            
            lang_key = language.lower()
            expected_keywords = keywords_by_lang.get(lang_key, ["import", "def", "function", "class"])
            
            has_code_keywords = any(kw in extracted for kw in expected_keywords)
            if not has_code_keywords:
                log.error(f"  ❌ Código extraído não contém keywords válidos de {language}: {extracted[:200]}")
                return ""
        
        return extracted

    def _is_language_contaminated(self, code: str, expected_language: str) -> bool:
        expected = expected_language.lower()
        if expected == "ruby":
            return bool(
                re.search(r"\bimport\s+{", code)
                or re.search(r"\bconst\s+\w+\s*=", code)
                or re.search(r"@Given\(", code)
            )
        if expected in ("typescript", "javascript"):
            return bool(
                re.search(r"\bdo\s+\|", code)
                or re.search(r"\bend\s*$", code, re.MULTILINE)
                or (re.search(r"@Given\(", code) and not re.search(r"@cucumber/cucumber", code))
            )
        if expected == "java":
            return bool(
                re.search(r"import\s+{.*}\s+from", code)
                or re.search(r"\bdo\s+\|", code)
            )
        return False

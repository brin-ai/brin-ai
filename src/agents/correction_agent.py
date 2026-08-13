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
from typing import Any, Dict, List, Optional

from datetime import datetime
from uuid import uuid4

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agents import agent_telemetry as telem
from src.agents.planning_agent import ExecutionPlan
from src.agents.project_tools import get_correction_tools
from src.core.diff_system import CodeDiff, DiffOperation, SearchReplaceEdit, compute_similarity
from src.core.error_analysis import ErrorAnalysis, ErrorHistory
from src.core.project_info import is_no_system_code
from src.core.step_coverage import compute_step_coverage, step_pattern_matches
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
    hooks = fault_analysis.get("failing_hooks") or []
    snippets = fault_analysis.get("step_snippets") or {}
    hook_snippets = fault_analysis.get("hook_snippets") or {}
    patterns = fault_analysis.get("error_patterns") or []
    if not (failing or hooks or patterns):
        return ""
    lines = ["\nFault localization (focus corrections on these implementations):"]
    first_failed = str(fault_analysis.get("first_failed_step") or "").strip()
    if first_failed:
        lines.append(
            f"  First failed item (root cause; later skipped steps are downstream): {first_failed}"
        )
        lines.append(
            "  Scope rule: fix this first failed item and strictly required shared setup/imports/helpers only; "
            "do not edit later skipped or unexecuted steps/assertions."
        )
    for hook in hooks[:3]:
        lines.append(f"  - {hook}")
        snip = hook_snippets.get(hook, "")
        if snip:
            lines.append(f"    Current hook implementation:\n    {snip[:200]}")
    for step in failing[:6]:
        lines.append(f"  - {step}")
        snip = snippets.get(step, "")
        if snip:
            lines.append(f"    Current implementation:\n    {snip[:200]}")
    if patterns:
        lines.append(f"  Error patterns: {', '.join(patterns[:4])}")
    return "\n".join(lines) + "\n"


_FRAMEWORK_DISPLAY = {
    "typescript": "Cucumber.js with TypeScript",
    "javascript": "Cucumber.js with JavaScript",
    "ruby": "Cucumber with Ruby",
    "java": "Cucumber-JVM with Java",
}


def _framework_display(language: str) -> str:
    """Persona de framework por linguagem (mesma taxonomia do UnifiedStepsAgent)."""
    return _FRAMEWORK_DISPLAY.get(
        (language or "").lower(), f"Cucumber with {(language or 'unknown').title()}"
    )


_SYSTEM_PROMPT_TEMPLATE = """\
You are an expert BDD automation engineer specialized in {framework_display}.

You fix one broken {language} Cucumber step-definition file.

Rules:
- Preserve working code when possible
- Fix syntax first, then step-matching/runtime issues
- Return the complete corrected file
- Return raw code only, with no markdown fences and no code markers
- No placeholders, no TODO, no pending/undefined stubs
- Use only libraries available in the project
- When the failure is missing/incorrect setup or state isolation, add or fix Before/After hooks (reuse the project's World/support patterns); never delete existing hooks
- When the failure is a missing/wrong project API (import, helper, route, class or method signature), USE repo_navigation_tool / repo_symbols_tool / repo_semantic_search_tool to find the REAL definition in the target repo — do not guess or invent it. Exploring the repo is expected; only the file you are fixing is hidden.
- Do not explain the code

{language_specific_rules}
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
- To reference a REAL project API (import/helper/route/signature), you may first inspect the target repo with repo_navigation_tool / repo_symbols_tool / repo_semantic_search_tool; then output ONLY the JSON diffs
- No markdown, no prose, no trailing commas

{language_specific_rules}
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
- To reference a REAL project API (import/helper/route/signature), you may first inspect the target repo with repo_navigation_tool / repo_symbols_tool / repo_semantic_search_tool; then output ONLY the SEARCH/REPLACE blocks
- No prose, no markdown, no extra text outside the SEARCH/REPLACE blocks
- If no fix is possible, return an empty string

{language_specific_rules}
"""

_LANGUAGE_SYSTEM_RULES = {
    "typescript": """\
Language-specific guardrails (Cucumber.js / TypeScript):
- Keep the file TypeScript-only: no Ruby block syntax (`do ... end`) and no Java annotations.
- Import Cucumber APIs from `@cucumber/cucumber`; use `async function (...) {}` for steps/hooks that need World binding.
- Keep shared state on World fields such as `this.response`; never assign to `this` or `(this as any)`.
- For API/HTTP step definitions, never replace the system under test with in-memory arrays, fabricated response objects, fake routers/apps, swallowed local fallbacks, or hardcoded dummy bearer tokens; use the real project app/server plus its fixture/auth helpers.""",
    "javascript": """\
Language-specific guardrails (Cucumber.js / JavaScript):
- Keep the file JavaScript-only: no Ruby block syntax (`do ... end`) and no Java annotations.
- Import/require Cucumber APIs from `@cucumber/cucumber`, matching the project's module style.
- Use `async function (...) {}` for steps/hooks that need World binding; keep shared state on World fields such as `this.response`.
- For API/HTTP step definitions, never replace the system under test with in-memory arrays, fabricated response objects, fake routers/apps, swallowed local fallbacks, or hardcoded dummy bearer tokens; use the real project app/server plus its fixture/auth helpers.""",
    "ruby": """\
Language-specific guardrails (Cucumber / Ruby):
- Keep the file Ruby-only: no Cucumber.js imports, no top-level `const`/`let`, and no Java annotations.
- Define steps only with `Given`/`When`/`Then`; Cucumber-Ruby has no `And`/`But` step-definition methods.
- Keep shared state in instance variables / World helpers, and preserve existing hooks.
- For Capybara/browser flows, use the configured driver DSL (`visit`, `find`, `click`, `double_click`, `fill_in`, `has_content?`) instead of hand-rolling interactions or inventing selectors.
- When RuboCop is enforced, fix style by delegating to helpers/framework APIs: short step blocks, short helper methods, parameter names with at least 3 chars, no unused local assignments (`Lint/UselessAssignment`), guard clauses over nested conditionals, no empty/broad `rescue`, and exactly one final newline.""",
    "java": """\
Language-specific guardrails (Cucumber-JVM / Java):
- Keep the file Java-only: no Cucumber.js imports and no Ruby block syntax (`do ... end`).
- Use `io.cucumber.java.en` annotations with correctly typed method parameters.
- Preserve the target package and public class name from the file path.
- Share state through the project's glue/DI context or existing base classes, never via ad-hoc statics or invented clients.""",
}


def _language_system_rules(language: str) -> str:
    return _LANGUAGE_SYSTEM_RULES.get((language or "").lower(), "")


def _build_correction_system_prompt(language: str) -> str:
    return _SYSTEM_PROMPT_TEMPLATE.format(
        language=language,
        framework_display=_framework_display(language),
        language_specific_rules=_language_system_rules(language),
    )


def _build_diff_system_prompt(language: str) -> str:
    return _DIFF_SYSTEM_PROMPT_TEMPLATE.format(
        language=language,
        language_specific_rules=_language_system_rules(language),
    )


def _build_search_replace_system_prompt(language: str) -> str:
    return _SEARCH_REPLACE_SYSTEM_PROMPT_TEMPLATE.format(
        language=language,
        language_specific_rules=_language_system_rules(language),
    )


def _step_ambiguity_guidance(language: str) -> str:
    lang = (language or "").lower()
    if lang == "java":
        return (
            "Avoid overlapping Cucumber annotations. If a broad regex overlaps a specific step, "
            "keep the specific annotation exact and narrow the broad one, e.g. "
            '`@Then("^I should be on the (?!password reset page)(.+)$")`.'
        )
    if lang in {"typescript", "javascript", "nodejs"}:
        return (
            "Avoid overlapping Cucumber.js expressions/regexes. If a broad regex overlaps a specific step, "
            "keep the specific step exact and narrow the broad one, e.g. "
            "`Then(/^I should be on the (?!password reset page)(.+)$/, function (pageName) { ... })`."
        )
    return (
        "Avoid overlapping Cucumber regexes. If a feature has both a specific step and a parameterized "
        'variant, e.g. "I should be on the password reset page" and "I should be on the <page>", '
        "keep the specific step exact and narrow the broad one with a negative lookahead such as "
        "`Then(/^I should be on the (?!password reset page)(.+)$/)`."
    )


class CorrectionAgent:
    """
    Agente de correção e revisão de qualidade.

    Usa o histórico completo de erros para aprender com tentativas anteriores
    e evitar ciclos de correção que não avançam.
    
    Suporta dois modos:
    - analyze_and_diff(): Retorna lista de diffs (mudanças cirúrgicas) - NOVO
    - correct(): Retorna código completo corrigido - LEGADO (fallback)
    """

    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None, use_diffs: bool = True, use_memory: bool = True):
        """Inicializa o agente de correção auto-contido (create_agent ReAct + memória própria)."""
        self.llm = llm
        self.capabilities = getattr(llm, "_brin_capabilities", None)
        self.timeout_seconds = timeout_seconds
        self.tool_timeout_seconds = 15
        self.use_diffs = use_diffs
        # use_memory mantido por compat; a memória agora é o checkpointer do create_agent.

        self.checkpointer = InMemorySaver()
        self.thread_id = f"correction-{uuid4().hex[:8]}"
        self._agent = None
        self._agent_system_prompt: Optional[str] = None

        # Telemetria acumulada (extraída do result de cada invoke).
        self._prompt_artifacts: List[dict] = []
        self._tool_events: List[Any] = []
        self._context_reset_events: List[dict] = []
        self._usage_ai_offsets: Dict[str, int] = {}
        self._tool_message_offsets: Dict[str, int] = {}

        if self.capabilities is not None:
            cap = self.capabilities
            log.info(
                f"  🧩 Capabilities: tools={cap.supports_tools} "
                f"json_mode={cap.supports_json_mode} prefill={cap.supports_prefill_assistant}"
            )

    def _ensure_agent(self, system_prompt: str) -> None:
        """(Re)constrói o create_agent quando o system prompt muda (por linguagem/modo)."""
        if self._agent is not None and system_prompt == self._agent_system_prompt:
            return
        self._agent_system_prompt = system_prompt
        self._agent = create_agent(
            model=self.llm,
            tools=get_correction_tools(),     # ← o LLM chama estas tools sozinho (ReAct)
            system_prompt=system_prompt,
            checkpointer=self.checkpointer,
            name="CorrectionAgent",
        )

    def _invoke_agent(self, user_prompt: str) -> Any:
        """Invoca o grafo create_agent (ReAct); recupera se estourar o recursion_limit."""
        return telem.invoke_react_with_recovery(
            self._agent, self.llm, user_prompt,
            thread_id=self.thread_id,
            recursion_limit=32,
            system_prompt=getattr(self, "_agent_system_prompt", None),
            agent_label="CorrectionAgent",
            timeout_seconds=getattr(self, "timeout_seconds", None),
        )

    # ------------------------------------------------------------------
    # Contrato consumido pelo pipeline (telemetria via agent_telemetry)
    # ------------------------------------------------------------------
    def consume_prompt_artifacts(self) -> List[dict]:
        artifacts = list(self._prompt_artifacts)
        self._prompt_artifacts = []
        return artifacts

    def clear_prompt_artifacts(self) -> None:
        self._prompt_artifacts = []

    def get_tool_runtime_summary(self) -> dict:
        return telem.summarize_tool_events(self._tool_events)

    def consume_tool_runtime_summary(self) -> dict:
        summary = telem.summarize_tool_events(self._tool_events)
        self._tool_events = []
        return summary

    def clear_tool_runtime_events(self) -> None:
        self._tool_events = []

    def consume_context_reset_summary(self) -> dict:
        events = list(self._context_reset_events)
        self._context_reset_events = []
        return {"reset_count": len(events), "events": events}

    def set_thread_id(self, thread_id: str) -> None:
        self.thread_id = thread_id
        log.debug(f"  🔑 CorrectionAgent: thread_id atualizado → {thread_id}")

    def _usage_from_result(self, result: Any) -> Dict[str, Any]:
        if not hasattr(self, "_usage_ai_offsets"):
            self._usage_ai_offsets = {}
        return telem.usage_delta_from_result(
            result,
            llm=self.llm,
            thread_id=self.thread_id,
            ai_offsets=self._usage_ai_offsets,
        )

    def _tool_events_from_result(self, result: Any) -> List[Any]:
        if not hasattr(self, "_tool_message_offsets"):
            self._tool_message_offsets = {}
        return telem.extract_tool_events_delta(
            result,
            thread_id=self.thread_id,
            tool_offsets=self._tool_message_offsets,
            agent_label="CorrectionAgent",
        )

    def clear_memory(
        self,
        *,
        reason: str = "manual",
        emit_log: bool = True,
        reset_thread_id: bool = False,
    ) -> None:
        previous = self.thread_id
        if reset_thread_id:
            self.thread_id = f"correction-{uuid4().hex[:8]}"
        self._context_reset_events.append({
            "timestamp": datetime.now().isoformat(),
            "agent_name": "CorrectionAgent",
            "reason": reason,
            "previous_thread_id": previous,
            "current_thread_id": self.thread_id,
        })
        if emit_log:
            log.debug(f"  🗑️  Contexto resetado para CorrectionAgent (reason={reason})")

    @staticmethod
    def _build_system_prompt(language: str) -> str:
        return _build_correction_system_prompt(language)

    @staticmethod
    def _build_diff_system_prompt(language: str) -> str:
        return _build_diff_system_prompt(language)

    @staticmethod
    def _build_search_replace_system_prompt(language: str) -> str:
        return _build_search_replace_system_prompt(language)

    def record_prompt_artifact(
        self,
        *,
        kind: str,
        system_prompt: str,
        user_prompt: str,
        prefill: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> str:
        artifact = telem.new_prompt_artifact(
            kind=kind,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            prefill=prefill or "",
            metadata=metadata,
        )
        self._prompt_artifacts.append(artifact)
        return artifact["artifact_id"]

    def record_prompt_response(self, artifact_id: Optional[str], response_text: Any, **kwargs: Any) -> None:
        usage = kwargs.get("usage") or getattr(self, "_pending_usage", None)
        telem.attach_response_text(self._prompt_artifacts, artifact_id, response_text, usage=usage)
        self._pending_usage = None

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
        """Invoca o agente de correção (create_agent ReAct, contrato {"messages"}).

        O LLM decide chamar as tools (error_classification, patch_scope, step_coverage,
        focal_context, assertion_plan, etc.) durante o loop ReAct. Retorna o texto final.
        """
        self._ensure_agent(system_prompt)
        result = self._invoke_agent(prompt)
        self._pending_usage = self._usage_from_result(result)
        self._tool_events.extend(self._tool_events_from_result(result))
        return telem.last_ai_text(result)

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
            system_prompt = (
                "You identify root cause patterns in code generation failures. "
                "Return only a concise plain-text analysis — no code, no markdown."
            )
            artifact_id = self.record_prompt_artifact(
                kind="correction_reflection",
                system_prompt=system_prompt,
                user_prompt=reflection_prompt,
                metadata={
                    "language": language,
                    "error_history_attempts": error_history.attempt_count,
                    "error_log_chars": len(error_log or ""),
                },
            )
            content = self._invoke_stateless(
                system_prompt,
                reflection_prompt,
            )
            self.record_prompt_response(artifact_id, content)
            if content and len(str(content).strip()) > 20:
                return str(content).strip()
        except Exception as exc:
            log.debug(f"  🪞 Reflexion falhou, continuando sem: {exc}")
        return ""

    def _invoke_diff_llm(self, system_prompt: str, prompt: str) -> str:
        """Invoca o LLM para geração de diffs e retorna texto bruto."""
        return self._invoke_stateless(system_prompt, prompt)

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
                "- Do NOT disable/suppress RuboCop (no `# rubocop:disable`).",
            ])
            # Extrai o limite CONCRETO e as linhas exatas da ofensa Layout/LineLength do
            # log (ex.: "...rb:8:81: C: Layout/LineLength: Line is too long. [92/80]"),
            # para instruir o modelo com precisão em vez do genérico "break long lines".
            line_length_offenses = re.findall(
                r"(\d+):\d+:\s*[CWEF]:\s*Layout/LineLength:[^\[]*\[(\d+)/(\d+)\]",
                error_log or "",
            )
            if line_length_offenses:
                max_len = line_length_offenses[0][2]
                offenders = ", ".join(
                    f"line {ln} ({actual} cols)"
                    for ln, actual, _ in line_length_offenses[:8]
                )
                lines.append(
                    f"- Layout/LineLength: the limit is {max_len} columns. Rewrite ONLY "
                    f"these lines to fit within <= {max_len} columns: {offenders}."
                )
                lines.append(
                    "- To shorten without changing behavior: split the call/arguments across "
                    "multiple lines, extract a local variable, or use a heredoc for long strings."
                )
                lines.append(
                    "- For long JS in `execute_script`, use a heredoc with one JS statement per "
                    "line: `<<~'JS'` without Ruby interpolation, or `<<~JS` when `#{...}` is needed."
                )
            # Orientação ESPECÍFICA por cop (Lint/SuppressedException, Metrics/*, etc.) —
            # cops semânticos que NÃO são auto-corrigíveis (nem por `rubocop -a`); só o
            # modelo resolve, então dizemos exatamente o que fazer para cada um.
            from src.core.rubocop_guidance import rubocop_cop_guidance
            lines.extend(rubocop_cop_guidance(error_log))
        elif category in {"cucumber_data_table", "qavajs_data_table"}:
            lines.extend([
                "- This is a Cucumber data table API issue.",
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
        elif category == "ruby_uninitialized_constant":
            lines.extend([
                "- This is a Ruby uninitialized constant failure in the Cucumber runtime.",
                "- Do not use namespaced service classes from context snippets unless the constant is proven loaded in this runtime.",
                "- For Rails data setup steps, prefer loaded ActiveRecord models directly, e.g. `Organisation.find_or_initialize_by(...)`, instead of `Db::...` service namespaces.",
                "- Fix the FIRST failed step; later skipped steps are downstream.",
            ])
        elif category == "selenium_stale_element":
            lines.extend([
                "- This is a Selenium stale element failure: the page DOM changed and a cached element/native node was reused.",
                "- Fix the FIRST failed step only; later skipped Cucumber steps are downstream symptoms.",
                "- Re-find the Capybara element immediately before each action/assertion after a DOM-changing event.",
                "- Prefer direct selectors for the current state, e.g. `find('li.editing input.edit', visible: :all)`, instead of `item = find_all(...).first; item.find(...)`.",
                "- If the input itself re-renders while setting text, use one `execute_script` that calls `document.querySelector(...)` inside the script and dispatches input/change events; do not pass a cached `native` element into JS.",
                "- Do not add Before/After hooks just to fix a stale element; keep the patch inside the first failed step unless the hook itself failed.",
            ])
        elif category == "selenium_storage_unavailable":
            lines.extend([
                "- Browser storage was accessed before the app page was loaded.",
                "- Do not call `localStorage` or `sessionStorage` in Before/After hooks while the browser is still on `data:`/blank pages.",
                "- Clear browser storage only after `visit(...)`, inside the page/background setup step, or use `Capybara.reset_sessions!` for hook cleanup.",
                "- If a Before/After hook is listed in fault localization, fix that hook first; skipped scenario steps are downstream.",
            ])
        elif category == "selenium_invalid_argument":
            lines.extend([
                "- Selenium rejected an invalid argument, commonly because a navigation target is not a valid URL/path.",
                "- Fix the FIRST failed browser/navigation step only; later skipped Cucumber steps are downstream symptoms.",
                "- Do not pass display names like `TodoMVC` directly to Selenium/Capybara navigation.",
                "- Map page names to a real app URL/path (for example `/`) or reuse the project's existing visit/navigation helper/base URL.",
            ])
        elif category == "capybara_ambiguous":
            lines.extend([
                "- This is a Capybara selector ambiguity; fix the FIRST failed step only and preserve earlier passing setup/email steps.",
                "- Do not scope form interactions to `body`; inspect/reuse the project's real main-content container (for example `#main` or `.main-content`).",
                "- If a field id/label appears in header/nav and page content, use `within(...)` plus `fill_in(field, with: value, match: :prefer_exact)` or a precise `find('input#...').set(value)` selector.",
                "- Do not loosen assertions or skip the interaction; keep the scenario's real browser flow.",
            ])
        elif category == "capybara_element_not_found":
            lines.extend([
                "- This is a Capybara missing-element/selector failure; fix the selector used by the FIRST failed step.",
                "- Do not invent containers such as `#main-content`; inspect/reuse the actual layout selector.",
                "- For Rails layouts, common real containers include `#main`, `section#main`, or a project-specific content wrapper. Use the selector that exists in the snapshot.",
                "- Avoid falling back to `body` for form fields when header/nav forms may duplicate ids or labels.",
            ])
        elif category == "step_definition_ambiguous":
            lines.extend([
                "- This is a Cucumber step-definition ambiguity: one feature step matches multiple step definitions.",
                "- Keep the specific step definition exact and narrow the broad/parameterized one.",
                f"- {_step_ambiguity_guidance(language)}",
                "- Do not remove required steps; make each concrete feature step resolve to exactly one implementation.",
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
            if language in {"typescript", "javascript", "nodejs"}:
                lines.append(
                    "- For JS/TS API tests, do not mask timeouts with in-memory/local response fallbacks or fake bearer tokens; reuse the project's real auth/setup helpers."
                )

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

    def _validate_step_definition_completeness(self, plan: ExecutionPlan, code: str) -> None:
        language = self._normalize_language(plan)
        coverage = compute_step_coverage(plan.steps_to_implement or [], code or "", language)
        expected = int(coverage.get("expected_steps", 0) or 0)
        covered = int(coverage.get("covered_steps", 0) or 0)
        ambiguous = int(coverage.get("ambiguous_step_count", 0) or 0)

        if expected <= 0:
            return
        if covered != expected:
            missing = coverage.get("missing_steps") or []
            raise ValueError(
                "correction reduced coverage for the expected steps "
                f"(covered={covered}/{expected}); "
                f"uncovered steps: {missing[:5]}"
            )
        if ambiguous:
            ambiguous_steps = coverage.get("ambiguous_steps") or []
            details = []
            for item in ambiguous_steps[:3]:
                step = item.get("step", "")
                patterns = item.get("matching_patterns", [])
                details.append(f"{step!r} matches {patterns!r}")
            detail_text = "; ".join(details)
            raise ValueError(
                "correction produced ambiguous step definitions "
                f"({ambiguous} step(s) with multiple matches): {detail_text}. "
                f"{_step_ambiguity_guidance(language)}"
            )

    @staticmethod
    def _snippet_line_index(code: str, snippet: str) -> Optional[int]:
        if not code or not snippet:
            return None
        offset = code.find(snippet)
        if offset < 0:
            stripped = snippet.strip()
            offset = code.find(stripped) if stripped else -1
        if offset < 0:
            return None
        return code[:offset].count("\n")

    @staticmethod
    def _step_pattern_before_line(code: str, language: str, line_index: int) -> Optional[str]:
        lines = (code or "").splitlines()
        if line_index < 0 or line_index >= len(lines):
            return None
        lang = (language or "").lower()
        start = max(0, line_index - 80)
        candidates = range(line_index, start - 1, -1)

        if lang == "ruby":
            quote_re = re.compile(
                r"""^\s*(?P<kw>Given|When|Then|And|But)\s*(?:\(\s*)?(?P<quote>['"])(?P<pattern>(?:\\.|(?!(?P=quote)).)*)(?P=quote)""",
                re.IGNORECASE,
            )
            regex_re = re.compile(
                r"""^\s*(?P<kw>Given|When|Then|And|But)\s*(?:\(\s*)?/\^?(?P<pattern>.+?)\$?/""",
                re.IGNORECASE,
            )
            for idx in candidates:
                match = quote_re.search(lines[idx]) or regex_re.search(lines[idx])
                if match:
                    return f"{match.group('kw')} {match.group('pattern')}"
            return None

        if lang in {"typescript", "javascript", "nodejs"}:
            quote_re = re.compile(
                r"""^\s*(?P<kw>Given|When|Then|And|But|defineStep)\s*\(\s*(?P<quote>['"`])(?P<pattern>(?:\\.|(?!(?P=quote)).)*)(?P=quote)""",
                re.IGNORECASE,
            )
            for idx in candidates:
                match = quote_re.search(lines[idx])
                if match:
                    kw = match.group("kw")
                    pattern = match.group("pattern")
                    return pattern if kw.lower() == "definestep" else f"{kw} {pattern}"
            return None

        if lang == "java":
            annotation_re = re.compile(
                r'^\s*@(?P<kw>Given|When|Then|And|But)\s*\(\s*"(?P<pattern>(?:\\.|[^"])*)',
                re.IGNORECASE,
            )
            for idx in candidates:
                match = annotation_re.search(lines[idx])
                if match:
                    return f"{match.group('kw')} {match.group('pattern')}"
            return None

        return None

    @staticmethod
    def _fault_terms(fault_analysis: Optional[dict]) -> List[str]:
        if not fault_analysis:
            return []
        terms: List[str] = []
        for value in [fault_analysis.get("first_failed_step")]:
            if value:
                terms.append(str(value))
        for key in ("failing_steps", "error_patterns"):
            for value in fault_analysis.get(key) or []:
                if value:
                    terms.append(str(value))
        deduped: List[str] = []
        for term in terms:
            clean = term.strip()
            if clean and clean not in deduped:
                deduped.append(clean)
        return deduped

    @staticmethod
    def _step_matches_fault_term(step_pattern: str, fault_term: str) -> bool:
        if not step_pattern or not fault_term:
            return False
        if step_pattern_matches(fault_term, step_pattern) or step_pattern_matches(step_pattern, fault_term):
            return True
        normalize = lambda text: re.sub(
            r"\s+",
            " ",
            re.sub(r"^(given|when|then|and|but)\s+", "", text, flags=re.IGNORECASE).strip().lower(),
        )
        step_norm = normalize(step_pattern)
        fault_norm = normalize(fault_term)
        return bool(
            step_norm
            and fault_norm
            and (step_norm == fault_norm or step_norm in fault_norm or fault_norm in step_norm)
        )

    def _validate_patch_scope_against_fault(
        self,
        *,
        current_code: str,
        language: str,
        snippets: List[str],
        fault_analysis: Optional[dict],
    ) -> None:
        fault_terms = self._fault_terms(fault_analysis)
        if not fault_terms:
            return
        focused_hooks = (fault_analysis or {}).get("failing_hooks") or []
        violations: List[str] = []
        for snippet in snippets:
            line_index = self._snippet_line_index(current_code, snippet)
            if line_index is None:
                continue
            step_pattern = self._step_pattern_before_line(current_code, language, line_index)
            if not step_pattern:
                continue
            if focused_hooks and not (fault_analysis or {}).get("failing_steps"):
                violations.append(step_pattern)
                continue
            if any(self._step_matches_fault_term(step_pattern, term) for term in fault_terms):
                continue
            violations.append(step_pattern)
        if violations:
            examples = "; ".join(violations[:3])
            raise ValueError(
                "patch modifies a step outside the first failing item "
                f"({examples}). First fix only the step/hook indicated by fault localization; "
                "later skipped or not-yet-executed steps are downstream symptoms."
            )

    def _validate_diffs_against_fault_scope(
        self,
        current_code: str,
        language: str,
        diffs: List[CodeDiff],
        fault_analysis: Optional[dict],
    ) -> None:
        snippets = [diff.old_code for diff in diffs if isinstance(diff.old_code, str) and diff.old_code.strip()]
        self._validate_patch_scope_against_fault(
            current_code=current_code,
            language=language,
            snippets=snippets,
            fault_analysis=fault_analysis,
        )

    def _validate_search_replace_against_fault_scope(
        self,
        current_code: str,
        language: str,
        edits: List[SearchReplaceEdit],
        fault_analysis: Optional[dict],
    ) -> None:
        snippets = [edit.search for edit in edits if isinstance(edit.search, str) and edit.search.strip()]
        self._validate_patch_scope_against_fault(
            current_code=current_code,
            language=language,
            snippets=snippets,
            fault_analysis=fault_analysis,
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
        generation_context: Optional[str] = None,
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
        generation_block = (
            f"\nHow the generator produced this code (study its choices to avoid repeating mistakes):\n{generation_context}\n"
            if generation_context else ""
        )
        rag_section = (rag_context or "").strip()
        rag_block = f"\nReference fixes:\n{rag_section}\n" if rag_section else ""
        feature_block = (
            f"\nFeature file (complete):\n{plan.feature_content}\n"
            if getattr(plan, "feature_content", None)
            else ""
        )
        system_code_block = (
            f"\nSystem code context:\n{plan.system_code_summary}\n"
            if not is_no_system_code(getattr(plan, "system_code_summary", None))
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
{generation_block}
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
6. If Fault localization is present, patch the first failed item only; do not patch downstream skipped or unexecuted steps/assertions.
{compact_guardrails}

Return ONLY the JSON array of diffs. No markdown, no extra prose.
"""
        
        diff_system_prompt = self._build_diff_system_prompt(language)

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
        log.debug(f"  ◀ CorrectionAgent[json_diff] resposta final (primeiros 500 chars): {response_text[:500]}")

        parse_error: Optional[Exception] = None
        if self._response_requests_more_context(response_text):
            parse_error = ValueError("Model requested context that was already provided")
            log.warning("  ⚠️  Modelo pediu mais contexto mesmo com arquivo/log já incluídos.")
        else:
            try:
                diffs = self._parse_diffs_from_response(response_text)
                self._validate_diffs_against_fault_scope(
                    current_code,
                    language,
                    diffs,
                    fault_analysis,
                )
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
                f"Model without JSON mode returned invalid diffs; fallback to another strategy: {parse_error}"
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
7) If Fault localization is present, patch the first failed item only; do not patch downstream skipped or unexecuted steps/assertions.

Project:
{plan_summary}

Steps:
{steps_list}

Current code ({language}):
{compact_file_block}

Error summary:
{error_struct}

{forbidden_modules_block}
{fault_block}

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
        log.debug(f"  ◀ CorrectionAgent[json_diff] retry resposta (primeiros 500 chars): {retry_response[:500]}")

        if self._response_requests_more_context(retry_response):
            raise ValueError("Model kept requesting context that was already provided")

        try:
            diffs = self._parse_diffs_from_response(retry_response)
            self._validate_diffs_against_fault_scope(
                current_code,
                language,
                diffs,
                fault_analysis,
            )
            log.info(f"  ✅ Retry gerou {len(diffs)} diff(s) válidos")
            for i, diff in enumerate(diffs, 1):
                log.info(f"    {i}. [{diff.operation.value}] {diff.reason[:60]}")
            return diffs
        except Exception as retry_error:
            log.error(f"  ❌ Retry também falhou ao parsear diffs: {retry_error}")
            log.warning(f"  Retry response recebida: {retry_response[:1000]}")
            raise ValueError(f"Could not generate valid diffs: {retry_error}")
    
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
                    raise ValueError(f"Response is not valid JSON: {e2}")
        
        if isinstance(diffs_data, dict):
            # Alguns modelos retornam objeto único em vez de array
            diffs_data = [diffs_data]
        
        if not isinstance(diffs_data, list):
            raise ValueError("JSON response must be an array (or a single object)")
        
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
                    raise ValueError("diff contains invalid formatting artifacts")
                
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
            raise ValueError("No valid diffs were generated")
        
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
        generation_context: Optional[str] = None,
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
        generation_block = (
            f"\nHow the generator produced this code (study its choices to avoid repeating mistakes):\n{generation_context}\n"
            if generation_context else ""
        )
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
            if not is_no_system_code(getattr(plan, "system_code_summary", None))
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
{generation_block}
{rag_block}

Generate SEARCH/REPLACE patches only.
IMPORTANT: copy the SEARCH block text exactly from "Current file" above — do not rephrase or reformat.
All required context is already provided above. Never ask for the file or logs.
Use this order: first fix syntax blockers, then undefined/pending steps.
Never reintroduce forbidden modules/packages listed above.
For connection/runtime HTTP failures, prefer existing project HTTP clients or base URL helpers over hardcoded localhost ports.
If Fault localization is present, patch the first failed item only; do not patch downstream skipped or unexecuted steps/assertions.
Do not rewrite the full file.
"""

        system_prompt = self._build_search_replace_system_prompt(language)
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
        response_text = self._invoke_diff_llm(system_prompt, prompt)
        self.record_prompt_response(artifact_id, response_text)
        edits = self._parse_search_replace_from_response(response_text)
        if not edits:
            raise ValueError("No valid SEARCH/REPLACE edits were generated")
        self._validate_search_replace_against_fault_scope(
            current_code,
            language,
            edits,
            fault_analysis,
        )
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
        generation_context: Optional[str] = None,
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
        generation_block = (
            f"\nHow the generator produced this code (study its choices to avoid repeating mistakes):\n{generation_context}\n"
            if generation_context else ""
        )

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

        system_prompt = self._build_system_prompt(language)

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
            if not is_no_system_code(getattr(plan, "system_code_summary", None))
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
{generation_block}
{rag_block}

Instructions:
- Fix the observed failure without deleting valid steps
- If fault localization is present, fix the first failed item first; do not change later skipped or unexecuted steps/assertions unless the first failed item strictly requires a shared helper/import change
- Keep the step text exactly aligned with the feature
- {_step_ambiguity_guidance(language)}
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
            log.debug(f"  ◀ CorrectionAgent[full_regen] resposta final (primeiros 500 chars): {raw[:500]}")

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
            raise ValueError("CorrectionAgent could not produce valid code")

        if self._is_language_contaminated(corrected, language):
            raise ValueError(f"CorrectionAgent generated code contaminated by another language ({language})")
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
        
        system_prompt = self._build_system_prompt(language)
        artifact_id = self.record_prompt_artifact(
            kind="correction_force_full",
            system_prompt=system_prompt,
            user_prompt=prompt,
            metadata={
                "language": language,
                "mode": "force_full_correction",
            },
        )
        raw = self._invoke_stateless(system_prompt, prompt)
        self.record_prompt_response(artifact_id, raw)
        log.debug(f"  ◀ CorrectionAgent[force_full] resposta (primeiros 500 chars): {raw[:500]}")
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

"""
UnifiedStepsAgent — Agente unificado de geração de step definitions BDD.

Este agente substitui NodeStepsAgent, RubyStepsAgent e JavaStepsAgent,
adaptando-se dinamicamente à linguagem do projeto.

Características:
- Suporte para TypeScript, JavaScript, Ruby e Java
- Prompts adaptados por linguagem com regras específicas
- Detecção automática de frameworks e bibliotecas
- Validação pré e pós geração
- Prefilling inteligente para guiar o LLM
- Sistema de exemplos contextuais

Benefícios da unificação:
- Consistência: mesma lógica de geração para todas as linguagens
- Manutenibilidade: um único ponto de mudança
- Avaliação: resultados comparáveis entre linguagens
- Evolução: melhorias aplicadas a todas as linguagens simultaneamente
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agents import agent_telemetry as telem
from src.agents.planning_agent import ExecutionPlan
from src.agents.project_tools import get_generation_tools
from src.core.dependency_extractor import DependencyExtractor
from src.core.diff_system import (
    CodeDiff,
    DiffApplicator,
    SearchReplaceApplicator,
    SearchReplaceEdit,
)
from src.core.language_validators import (
    ValidationSeverity,
    node_low_fidelity_sut_fake_hits,
    validate_code,
)
from src.core.syntax_validator import mask_strings_and_comments
from src.core.step_coverage import (
    compute_step_coverage,
    extract_step_patterns as core_extract_step_patterns,
    step_pattern_matches as core_step_pattern_matches,
    strip_step_attachment,
)
from src.utils.code_extractor import (
    CODE_END_MARKER,
    CODE_START_MARKER,
    contains_generation_artifacts,
    extract_code,
    is_conversational_response,
    sanitize_code_artifacts,
)
from src.core.lint_profile import infer_lint_profile
from src.core.prompt_context import feature_uses_http, system_code_matches_target
from src.core.project_info import is_no_system_code
from src.utils.java_targeting import infer_java_package_from_target_file
from src.utils.logger import log


class UnifiedStepsAgent:
    """
    Agente unificado que gera step definitions para TypeScript, JavaScript, Ruby e Java.
    
    O agente se adapta automaticamente à linguagem do projeto através do ExecutionPlan,
    aplicando regras e padrões específicos de cada ecossistema.
    """
    
    # Persona por framework/linguagem — o system prompt passa a declarar diretamente
    # a especialização (o modelo que gera código já domina a sintaxe; a persona
    # ancora o ecossistema Cucumber correto de cada linguagem).
    FRAMEWORK_DISPLAY = {
        "typescript": "Cucumber.js with TypeScript",
        "javascript": "Cucumber.js with JavaScript",
        "ruby": "Cucumber with Ruby",
        "java": "Cucumber-JVM with Java",
    }

    # System prompt base — persona + contrato de saída (enxuto). Regras óbvias de
    # sintaxe foram removidas de propósito: um modelo gerador de código já as conhece.
    SYSTEM_PROMPT_TEMPLATE = """You are an expert BDD automation engineer specialized in {framework_display}.

You write ONE complete {language_display} Cucumber step-definition file that runs as-is.

Output contract:
- Output raw code only — no markdown fences, no prose, no code markers.
- Implement every requested step pattern; no placeholders, TODOs, or pending/undefined stubs.
- Use only the project's available dependencies; prefer its detected HTTP and assertion libraries.
- Each concrete feature step must resolve to exactly one step definition (no ambiguous or overlapping patterns); reuse a parameterized definition only when it genuinely covers several requested steps.
- Reuse the project's existing helpers, hooks and World/support patterns instead of inventing new ones.

{language_specific_rules}

{dependencies_context}
"""

    # Regras específicas por linguagem — SÓ o não-óbvio: peculiaridades do Cucumber
    # de cada ecossistema, binding de World e itens de lint que costumam quebrar o run.
    LANGUAGE_RULES = {
        "typescript": r"""Ecosystem notes (Cucumber.js / TypeScript):
- Import Given/When/Then and the hooks you use from '@cucumber/cucumber'.
- Use `async function (...) {}` (NOT arrow functions) for steps and hooks so `this` binds to the Cucumber World.
- Setup/teardown via Before/After (BeforeAll/AfterAll for one-time setup); keep shared state on `this`.
- For API/HTTP scenarios, exercise the real project app/server and real fixture/auth helpers. Do NOT simulate endpoints/responses with local arrays, in-memory collections, fallback response objects, fake routers/apps, or hardcoded dummy bearer tokens.
- Reuse the project's World/support and configured client (see features/support/world, hooks and cucumber config): call the existing driver/HTTP client (supertest/axios/Playwright) and helpers on `this` instead of re-creating setup or the system under test. Keep steps short and delegating.""",

        "javascript": r"""Ecosystem notes (Cucumber.js / JavaScript):
- Import/require Given/When/Then and the hooks you use from '@cucumber/cucumber', matching the project's module style (ESM `import` vs CommonJS `require`).
- Use `async function (...) {}` (NOT arrow functions) for steps and hooks so `this` binds to the Cucumber World.
- Setup/teardown via Before/After (BeforeAll/AfterAll for one-time setup); keep shared state on `this`.
- For API/HTTP scenarios, exercise the real project app/server and real fixture/auth helpers. Do NOT simulate endpoints/responses with local arrays, in-memory collections, fallback response objects, fake routers/apps, or hardcoded dummy bearer tokens.
- Reuse the project's World/support and configured client (see features/support/world, hooks and cucumber config): call the existing driver/HTTP client (supertest/axios/Playwright) and helpers on `this` instead of re-creating setup or the system under test. Keep steps short and delegating.""",

        "ruby": r"""Ecosystem notes (Cucumber / Ruby):
- Define steps ONLY with Given/When/Then. Cucumber-Ruby has NO `And`/`But` step methods — And/But lines in the feature are matched by the same Given/When/Then definitions.
- When the project uses `# frozen_string_literal: true`, keep it as the first line, followed by a blank line.
- Setup/teardown via `Before do ... end` / `After do ... end`; keep shared state in instance variables (`@ivar`) / the World.
- In Rails snapshots, do not call service namespaces from context snippets (for example `Db::...`) unless the constant is proven loaded in the Cucumber runtime. For feature table setup, prefer loaded ActiveRecord models directly, such as `Organisation.find_or_initialize_by(...)` and `User.find_or_initialize_by(...)`.
- For browser apps, do not call `localStorage`/`sessionStorage` in Before/After before a `visit`; storage is unavailable on `data:`/blank pages. Clear storage after visiting the app URL or use `Capybara.reset_sessions!` in hooks.
- Use the configured driver's DSL instead of hand-rolling interactions. With Capybara use `visit`, `find`, `click`, `double_click`, `fill_in`, `has_content?` (and Selenium's `action`/ActionBuilder for gestures). Do NOT reimplement something the driver already provides (e.g. a manual double-click loop) — that is both wrong and trips rubocop `Metrics/*`.
- Avoid overlapping Cucumber regexes. If the feature has both a specific step and a placeholder/parameterized variant (e.g. `I should be on the password reset page` and `I should be on the <page>`), keep the specific step exact and narrow the broad one with a negative lookahead such as `Then(/^I should be on the (?!password reset page)(.+)$/)`.
- For Capybara wording like "within the main body", inspect/reuse the project's actual main content selector (`#main`, `section#main`, `.main-content`, etc.); do not invent selectors such as `#main-content`, and do not fall back to `body` when header/nav forms may duplicate field ids or labels. Use `match: :prefer_exact` or a precise CSS selector for duplicated form fields.
- RuboCop is often enforced — write lint-clean, SHORT code: keep each step block small (usually <=25 lines; long steps fail `Metrics/BlockLength`) and delegate setup/JS fallbacks to helper methods; keep helpers small and mostly delegating (long, branchy helpers fail `Metrics/MethodLength`, `Metrics/AbcSize`, `Metrics/CyclomaticComplexity`, `Metrics/PerceivedComplexity`); name parameters with ≥3 chars (`element`, not `el`); do not leave unused local assignments (`Lint/UselessAssignment`); prefer a guard clause (`return if ...`) over wrapping the body in a conditional; use modifier `if`/`unless` for single-line bodies; do NOT prefix a used block parameter with `_`; never `rescue` and silently swallow an exception (handle it or re-raise); end the file with a single trailing newline (no extra blank lines/whitespace).""",

        "java": r"""Ecosystem notes (Cucumber-JVM / Java):
- Use the io.cucumber.java.en annotations (@Given/@When/@Then) with correctly typed method parameters.
- The public class name and the package declaration must match the target file path.
- Share state via the glue/DI context (e.g. constructor injection), never via statics; setup/teardown via @Before/@After.
- Reuse the project's glue base classes, hooks and configured client (RestAssured/OkHttp for HTTP, Selenium Page Objects / WebDriver DSL for UI) instead of re-implementing setup or interactions. Prefer the project's HTTP/base-URL helpers over hardcoded localhost ports. Keep step methods short and delegating.""",
    }

    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None):
        """Inicializa o agente auto-contido (create_agent ReAct + memória própria)."""
        self.llm = llm
        self.capabilities = getattr(llm, "_brin_capabilities", None)
        self.timeout_seconds = timeout_seconds
        self.tool_timeout_seconds = 15
        self.dep_extractor = DependencyExtractor()

        # create_agent é construído lazy: o system prompt depende da linguagem.
        self.checkpointer = InMemorySaver()
        self.thread_id = f"steps-{uuid4().hex[:8]}"
        self._agent = None
        self._agent_system_prompt: Optional[str] = None

        # Telemetria acumulada (extraída do result de cada invoke).
        self._prompt_artifacts: List[Dict[str, Any]] = []
        self._tool_events: List[Any] = []
        self._context_reset_events: List[Dict[str, Any]] = []
        self._usage_ai_offsets: Dict[str, int] = {}
        self._tool_message_offsets: Dict[str, int] = {}

        if self.capabilities is not None:
            cap = self.capabilities
            log.info(
                f"  🧩 Capabilities: tools={cap.supports_tools} "
                f"json_mode={cap.supports_json_mode} prefill={cap.supports_prefill_assistant}"
            )

    def _ensure_agent(self, system_prompt: str) -> None:
        """(Re)constrói o create_agent quando o system prompt muda (por linguagem)."""
        if self._agent is not None and system_prompt == self._agent_system_prompt:
            return
        self._agent_system_prompt = system_prompt
        self._agent = create_agent(
            model=self.llm,
            tools=get_generation_tools(),     # ← o LLM chama estas tools sozinho (ReAct)
            system_prompt=system_prompt,
            checkpointer=self.checkpointer,
            name="UnifiedStepsAgent",
        )

    def _invoke_agent(self, user_prompt: str) -> Any:
        """Invoca o grafo create_agent (ReAct); recupera se estourar o recursion_limit."""
        return telem.invoke_react_with_recovery(
            self._agent, self.llm, user_prompt,
            thread_id=self.thread_id,
            recursion_limit=32,
            system_prompt=getattr(self, "_agent_system_prompt", None),
            agent_label="UnifiedStepsAgent",
            timeout_seconds=getattr(self, "timeout_seconds", None),
        )

    # ------------------------------------------------------------------
    # Contrato consumido pelo pipeline (telemetria via agent_telemetry)
    # ------------------------------------------------------------------
    def _ensure_telemetry_buffers(self) -> None:
        if not hasattr(self, "_prompt_artifacts"):
            self._prompt_artifacts = []
        if not hasattr(self, "_tool_events"):
            self._tool_events = []
        if not hasattr(self, "_context_reset_events"):
            self._context_reset_events = []
        if not hasattr(self, "_usage_ai_offsets"):
            self._usage_ai_offsets = {}
        if not hasattr(self, "_tool_message_offsets"):
            self._tool_message_offsets = {}

    def consume_prompt_artifacts(self) -> List[Dict[str, Any]]:
        self._ensure_telemetry_buffers()
        artifacts = list(self._prompt_artifacts)
        self._prompt_artifacts = []
        return artifacts

    def clear_prompt_artifacts(self) -> None:
        self._ensure_telemetry_buffers()
        self._prompt_artifacts = []

    def get_tool_runtime_summary(self) -> Dict[str, Any]:
        self._ensure_telemetry_buffers()
        return telem.summarize_tool_events(self._tool_events)

    def consume_tool_runtime_summary(self) -> Dict[str, Any]:
        self._ensure_telemetry_buffers()
        summary = telem.summarize_tool_events(self._tool_events)
        self._tool_events = []
        return summary

    def clear_tool_runtime_events(self) -> None:
        self._ensure_telemetry_buffers()
        self._tool_events = []

    def consume_context_reset_summary(self) -> Dict[str, Any]:
        self._ensure_telemetry_buffers()
        events = list(self._context_reset_events)
        self._context_reset_events = []
        return {"reset_count": len(events), "events": events}

    def set_thread_id(self, thread_id: str) -> None:
        self.thread_id = thread_id
        log.debug(f"  🔑 UnifiedStepsAgent: thread_id atualizado → {thread_id}")

    def _usage_from_result(self, result: Any) -> Dict[str, Any]:
        self._ensure_telemetry_buffers()
        return telem.usage_delta_from_result(
            result,
            llm=self.llm,
            thread_id=self.thread_id,
            ai_offsets=self._usage_ai_offsets,
        )

    def _tool_events_from_result(self, result: Any) -> List[Any]:
        self._ensure_telemetry_buffers()
        return telem.extract_tool_events_delta(
            result,
            thread_id=self.thread_id,
            tool_offsets=self._tool_message_offsets,
            agent_label="UnifiedStepsAgent",
        )

    def clear_memory(
        self,
        *,
        reason: str = "manual",
        emit_log: bool = True,
        reset_thread_id: bool = False,
    ) -> None:
        self._ensure_telemetry_buffers()
        previous = self.thread_id
        if reset_thread_id:
            self.thread_id = f"steps-{uuid4().hex[:8]}"
        self._context_reset_events.append({
            "timestamp": datetime.now().isoformat(),
            "agent_name": "UnifiedStepsAgent",
            "reason": reason,
            "previous_thread_id": previous,
            "current_thread_id": self.thread_id,
        })
        if emit_log:
            log.debug(f"  🗑️  Contexto resetado para UnifiedStepsAgent (reason={reason})")

    # Registro manual de prompts (usado pelo relaxed fallback).
    def record_prompt_artifact(
        self,
        *,
        kind: str,
        system_prompt: str,
        user_prompt: str,
        prefill: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        self._ensure_telemetry_buffers()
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
        self._ensure_telemetry_buffers()
        usage = kwargs.get("usage") or getattr(self, "_pending_usage", None)
        telem.attach_response_text(self._prompt_artifacts, artifact_id, response_text, usage=usage)
        self._pending_usage = None
    
    def generate(self, plan: ExecutionPlan, rag_context: Optional[str] = None) -> str:
        """
        Gera step definitions adaptadas à linguagem do projeto.
        
        Args:
            plan: ExecutionPlan contendo contexto completo do projeto
            rag_context: Contexto opcional do RAG com exemplos similares
            
        Returns:
            Código completo com step definitions
        """
        language = (plan.language or "").lower()
        if language == "nodejs":
            language = "typescript" if plan.file_extension == ".ts" else "javascript"
        
        log.info(f"  🎯 UnifiedStepsAgent gerando para {language.upper()}...")
        log.info(f"  📋 {len(plan.steps_to_implement)} step(s) a implementar")
        
        # 1. Detectar dependências e frameworks
        repo_path = Path(plan.snapshot_path)
        deps = self._extract_dependencies(repo_path, language)
        
        # 2. Identificar bibliotecas HTTP e assertions
        # Priorizar valores do ProjectKnowledge quando disponíveis
        if plan.project_knowledge:
            http_lib = plan.project_knowledge.http_client or self._detect_http_library(deps, language)
            assertion_lib = plan.project_knowledge.assertion_library or self._detect_assertion_library(deps, language)
        else:
            http_lib = self._detect_http_library(deps, language)
            assertion_lib = self._detect_assertion_library(deps, language)

        if language == "ruby":
            project_framework = getattr(getattr(plan, "project_info", None), "ruby_test_framework", None)
            if assertion_lib == "test-unit" and project_framework in {"rspec", "minitest"}:
                assertion_lib = project_framework
            if http_lib == "net-http":
                http_lib = "net/http"
        
        log.info(f"  📦 HTTP: {http_lib}, Assertions: {assertion_lib}")
        
        # 3. Construir system prompt adaptado
        system_prompt = self._build_system_prompt(language, deps)
        
        # 4. Construir user prompt com contexto do projeto
        user_prompt = self._build_user_prompt(plan, language, http_lib, assertion_lib, rag_context)
        
        # 5. Construir prefill inicial (primeiros imports/requires)
        prefill = self._build_prefill(plan, language, http_lib, assertion_lib)
        
        log.info(f"  📝 Prefill: {len(prefill.splitlines())} linhas")
        
        # Prefill agora é HINT no prompt (não há AIMessage de prefill no loop ReAct).
        if prefill:
            if language == "java":
                user_prompt += (
                    "\n\nReturn the full Java file, including any required `package` declaration before imports."
                    "\nPrefer this opening scaffold if it matches the project, but do not omit required lines that come before it:\n"
                    f"{prefill}\n"
                )
            else:
                user_prompt += (
                    "\n\nPrefer starting with this header and continue the same file:\n"
                    f"{prefill}\n"
                )

        self._ensure_agent(system_prompt)

        last_error = None
        for generation_try in range(1, 4):
            artifact = telem.new_prompt_artifact(
                kind="generation",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                prefill=prefill,
                metadata={
                    "language": language,
                    "generation_try": generation_try,
                    "scenario_name": plan.scenario_name,
                    "strategy": plan.strategy,
                    "steps_count": len(plan.steps_to_implement or []),
                    "codebase_context_chars": len(getattr(plan, "codebase_context", "") or ""),
                },
            )
            self._prompt_artifacts.append(artifact)

            # ReAct: o LLM decide chamar focal_context/assertion_plan/etc. sozinho.
            timeout_label = (
                f"{self.timeout_seconds}s"
                if getattr(self, "timeout_seconds", None)
                else "sem timeout"
            )
            log.info(
                "  ▶ UnifiedStepsAgent (ReAct): invocando agente "
                f"(try {generation_try}/3, prompt={len(user_prompt)} chars, "
                f"timeout={timeout_label})"
            )
            result = self._invoke_agent(user_prompt)
            raw_response = telem.last_ai_text(result).strip()
            usage = self._usage_from_result(result)
            telem.attach_response_from_result(artifact, result, llm=self.llm, usage=usage)
            tool_events = self._tool_events_from_result(result)
            self._tool_events.extend(tool_events)
            log.info(
                "  ◀ UnifiedStepsAgent (ReAct): resposta recebida "
                f"({len(raw_response)} chars)"
            )
            log.debug(
                "  ◀ UnifiedStepsAgent resposta final "
                f"(primeiros 300 chars): {raw_response[:300]}"
            )

            if (
                generation_try == 1
                and not tool_events
                and self._should_require_repo_tool_grounding(plan, language)
            ):
                last_error = "model replied without calling repository grounding tools"
                user_prompt += (
                    "\n\nYour previous reply did not call any repository/context tools. "
                    "For this API/HTTP scenario, call at least project_step_examples_tool "
                    "and one of repo_navigation_tool or repo_semantic_search_tool before "
                    "producing the final code. Then return the complete file."
                )
                continue

            if is_conversational_response(raw_response):
                last_error = "model returned conversational text instead of code"
                user_prompt += (
                    "\n\nYour previous reply was invalid. Return raw executable code only."
                )
                continue

            continuation = self._clean_response(raw_response, language)
            candidate = continuation

            generated = sanitize_code_artifacts(extract_code(candidate))
            if not generated:
                last_error = "could not extract valid code from the response"
                user_prompt += (
                    "\n\nYour previous reply did not contain executable code. Return raw code only."
                )
                continue

            if contains_generation_artifacts(generated):
                last_error = "output contains formatting artifacts (BEGIN/END/fences)"
                user_prompt += (
                    "\n\nYour previous reply included formatting artifacts. Return raw code only."
                )
                continue

            try:
                self._ensure_generation_not_truncated(generated, language, plan)
            except ValueError as completeness_error:
                last_error = str(completeness_error)
                last_error_lower = last_error.lower()
                if "duplicad" in last_error_lower or "duplicate" in last_error_lower:
                    user_prompt += (
                        "\n\nYour previous reply DEFINED THE SAME STEP PATTERN MORE THAN ONCE — "
                        "Cucumber rejects duplicate/ambiguous step definitions. Merge the duplicates into ONE "
                        "parameterized definition and return the COMPLETE file."
                    )
                elif any(
                    token in last_error_lower
                    for token in ("step(s)", "covered", "cobertos", "ambígu", "ambigu")
                ):
                    required_steps = "\n".join(f"- {s}" for s in plan.steps_to_implement)
                    guidance = (
                        "Each concrete step below must be covered by exactly one executable implementation."
                        if "ambígu" in last_error_lower or "ambigu" in last_error_lower
                        else "Each pattern must become an executable step definition."
                    )
                    user_prompt += (
                        "\n\nYour previous reply did not implement the required steps correctly. "
                        "Return the COMPLETE file with implementations for these exact patterns:\n"
                        f"{required_steps}\n"
                        f"{guidance}"
                    )
                else:
                    user_prompt += (
                        "\n\nYour previous reply looks incomplete or truncated. Return the COMPLETE file again."
                    )
                continue

            try:
                self._validate_generated_code(generated, language, plan)
            except ValueError as validation_error:
                last_error = str(validation_error)
                user_prompt += (
                    "\n\nYour previous reply failed local validation: "
                    f"{last_error}\n"
                    "Return a COMPLETE replacement file that fixes that issue while still "
                    "covering every required step."
                )
                continue
            log.info(f"  📄 Código gerado: {len(generated.splitlines())} linhas")
            return generated

        relaxed = self._generate_relaxed_fallback(plan, language, rag_context, last_error)
        if relaxed is not None:
            return relaxed

        raise ValueError(f"UnifiedStepsAgent failed to generate valid code: {last_error or 'no details'}")

    def _invoke_generation_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Invoca o agente ReAct com um system prompt específico (usado pelo fallback)."""
        self._ensure_agent(system_prompt)
        result = self._invoke_agent(user_prompt)
        self._pending_usage = self._usage_from_result(result)
        self._tool_events.extend(self._tool_events_from_result(result))
        return telem.last_ai_text(result)
    
    def _build_system_prompt(
        self, 
        language: str, 
        deps: List,
    ) -> str:
        """Constrói system prompt adaptado à linguagem."""
        
        language_display = {
            "typescript": "TypeScript",
            "javascript": "JavaScript",
            "ruby": "Ruby",
            "java": "Java"
        }.get(language, language.title())

        framework_display = self.FRAMEWORK_DISPLAY.get(language, f"Cucumber with {language_display}")

        # Regras específicas da linguagem
        lang_rules = self.LANGUAGE_RULES.get(language, "")

        # Contexto de dependências
        if deps:
            dep_names = ", ".join(d.name for d in deps[:12])
            dependencies_context = f"Allowed dependencies: {dep_names}"
        else:
            dependencies_context = ""

        return self.SYSTEM_PROMPT_TEMPLATE.format(
            language_display=language_display,
            framework_display=framework_display,
            language_specific_rules=lang_rules,
            dependencies_context=dependencies_context,
        )

    @staticmethod
    def _step_ambiguity_guidance(language: str) -> str:
        lang = (language or "").lower()
        if lang == "java":
            return (
                "If a broad regex overlaps a specific step, keep the specific annotation exact "
                "and narrow the broad one, e.g. "
                '`@Then("^I should be on the (?!password reset page)(.+)$")`.'
            )
        if lang in {"typescript", "javascript", "nodejs"}:
            return (
                "If a broad regex overlaps a specific step, keep the specific step exact "
                "and narrow the broad one, e.g. "
                "`Then(/^I should be on the (?!password reset page)(.+)$/, function (pageName) { ... })`."
            )
        return (
            "If a feature has both a specific step and a placeholder/parameterized variant "
            "(e.g. `I should be on the password reset page` and `I should be on the <page>`), "
            "keep the specific step exact and narrow the broad one with a negative lookahead such as "
            "`Then(/^I should be on the (?!password reset page)(.+)$/)`."
        )

    @staticmethod
    def _expected_java_class_name(plan: ExecutionPlan) -> str:
        class_name = Path(getattr(plan, "target_file", "") or "").stem.strip()
        return class_name or "StepDefinitions"
    
    def _build_user_prompt(
        self,
        plan: ExecutionPlan,
        language: str,
        http_lib: str,
        assertion_lib: str,
        rag_context: Optional[str] = None
    ) -> str:
        """Constrói user prompt com contexto do projeto."""

        # Lista de steps
        steps_list = "\n".join(f"{i+1}. {s}" for i, s in enumerate(plan.steps_to_implement))
        
        deps_summary = self._compact_prompt_block(plan.deps_context, 800)
        lang_summary = self._compact_prompt_block(plan.lang_context, 500)
        memory_summary = self._compact_prompt_block(getattr(plan, "memory_context", ""), 900)
        strategy_summary = self._compact_prompt_block(getattr(plan, "strategy", ""), 700)
        warnings_summary = [
            self._compact_prompt_block(warning, 220)
            for warning in (getattr(plan, "warnings", []) or [])[:3]
        ]
        project_knowledge_summary = self._compact_prompt_block(
            plan.project_knowledge.to_context_string(max_chars=1200)
            if getattr(plan, "project_knowledge", None)
            else "",
            1200,
        )
        codebase_summary = self._compact_prompt_block(getattr(plan, "codebase_context", ""), 2200)
        target_file = getattr(plan, "target_file", "")
        java_class_name = self._expected_java_class_name(plan) if language == "java" else ""
        java_package_name = infer_java_package_from_target_file(target_file) if language == "java" else None

        steps_present = getattr(plan, "steps_present_in_target_file", None) or []

        # Separa steps normais de steps com DataTable/DocString para instruções específicas
        datatable_steps = [s for s in plan.steps_to_implement if "[DataTable]" in s]
        docstring_steps = [s for s in plan.steps_to_implement if "[DocString]" in s]

        # Extract API symbols early so they can appear in hard constraints.
        # SÓ quando o system code está na MESMA família da linguagem-alvo: listar
        # símbolos JS como "Required identifiers to call" num teste Ruby é contaminação
        # (esses nomes não são chamáveis do Ruby) — ver auditoria de prompt.
        system_code = plan.system_code_summary or ""
        has_system_code = not is_no_system_code(system_code)
        sut_files = (getattr(plan, "raw_snapshot", None) or {}).get("system_code_files") or []
        system_code_same_language = system_code_matches_target(sut_files, language)
        api_symbols = (
            self._extract_api_symbols(system_code)
            if (has_system_code and system_code_same_language)
            else []
        )
        mock_ban_line = (
            "  Do NOT use jest.fn(), sinon.stub(), Promise.resolve({}), or any other mock pattern"
            if language in ("javascript", "typescript")
            else "  Do NOT stub or mock these APIs — call the real implementation"
        )

        prompt_parts = [
            f"Task: write the complete {language} step-definition file for this scenario.",
            "",
            f"Scenario: {plan.scenario_name}",
            *([f"Preferred HTTP library: {http_lib}"] if feature_uses_http(plan.feature_content) else []),
            f"Preferred assertion library: {assertion_lib}",
            "",
            "Exact step patterns to implement:",
            steps_list,
            "",
            "Hard constraints:",
            "- Tools available — call them to gather context BEFORE writing code: focal_context_tool, assertion_plan_tool, project_step_examples_tool, dependency_resolution_tool, extract_scenario_steps_tool, repo_navigation_tool, repo_symbols_tool, repo_semantic_search_tool",
            "- Ground your code in the REAL target repo: repo_navigation_tool (list_dir/grep/read_file), repo_symbols_tool (find the real class/method/route definitions), repo_semantic_search_tool (find code by concept, e.g. 'where auth token is validated'). Prefer real project APIs over invented helpers/mocks. Only the file you must generate is hidden — never copy other files verbatim, adapt to the current scenario.",
            "- When project_step_examples_tool returns recommended_reads or read_file_hint for relevant step/support files, inspect the top one or two with repo_navigation_tool.read_file before writing; snippets can be truncated, but the complete sibling files show the real selectors/helpers/style.",
            "- Be economical with tools: start with repo_symbols_tool / repo_semantic_search_tool (one call each gives the map/relevant snippets), then use repo_navigation_tool.read_file only for the few specific files you must inspect. A handful of tool calls is enough — then write the code. Do not browse file-by-file.",
            "- Call each tool with COMPLETE arguments copied from this prompt (scenario_name, steps, feature_content, repo_path, target_file); never pass empty/null arguments",
            "- Never ask for the feature or scenario again — it is all in this prompt or fetchable via the tools",
            "- Match the step text exactly (strip the [DataTable] / [DocString] annotation from the step string when writing the step definition)",
            "- Implement all listed steps",
            "- Reuse first: prefer the framework's built-in API and the project's existing helpers/World/support (see the env.rb / hooks / World / config and existing step definitions below) over writing new logic. Before hand-writing a helper, assume the framework already provides it — e.g. the configured browser driver already has click/double_click/fill/visit — and call that instead of reimplementing it.",
            "- Keep each step and helper short and delegating; avoid long, branchy custom methods (they fail lint complexity/size checks and are usually a sign you should be calling the framework or an existing helper).",
            "- Parameterization rule — CRITICAL: use Cucumber expressions {string}, {int}, {word}, {float} ONLY when the concrete feature step contains that type of value:",
            "    • {string} → ONLY for values that appear in QUOTES in the step text (e.g. \"book\", 'admin', \"GET\")",
            "    • {int}    → ONLY for bare integers (e.g. 200, 5, -1)",
            "    • {float}  → ONLY for bare decimal numbers",
            "    • {word}   → ONLY for single unquoted tokens (no spaces)",
            "    • Unquoted multi-word phrases must stay as LITERALS in the pattern",
            "    • Example: step `an authenticated GET request` → the word GET is unquoted, so keep it literal: Given(\"an authenticated GET request\", ...)",
            "    • Example: step `an existing \"book\" with id \"9a6e0804\"` → both quoted values can use {string}: Given(\"an existing {string} with id {string}\", ...)",
            "- ONE parameterized definition can cover multiple listed steps when all differ only in quoted/numeric values",
            *(
                [
                    "- SYSTEM CODE IS AVAILABLE — you MUST use its APIs instead of inventing mocks or stubs:",
                    f"  Required identifiers to call: {', '.join(api_symbols)}",
                    mock_ban_line,
                ]
                if api_symbols else
                ["- Use the system code APIs provided below — do NOT invent mock implementations when system code is available"]
            ),
        ]

        lint_block = self._lint_profile_block(plan, language)
        if lint_block:
            prompt_parts.extend(["", lint_block])

        if datatable_steps:
            prompt_parts.extend([
                "",
                "⚠️  DataTable steps — these steps receive a Cucumber DataTable as their LAST parameter:",
                *[f"  - {s.replace(' [DataTable]', '')}" for s in datatable_steps],
                "   → The step definition MUST accept a dataTable parameter (e.g. `async function(dataTable)`)",
                "   → Use dataTable.hashes() for rows-as-objects or dataTable.rows() for raw arrays",
            ])

        if docstring_steps:
            prompt_parts.extend([
                "",
                "⚠️  DocString steps — these steps receive a multi-line string as their LAST parameter:",
                *[f"  - {s.replace(' [DocString]', '')}" for s in docstring_steps],
                "   → The step definition MUST accept a docString parameter (e.g. `async function(docString)`)",
            ])

        if "background:" in (plan.feature_content or "").lower():
            prompt_parts.extend([
                "",
                "⚠️  This feature has a Background — its steps run BEFORE EVERY scenario:",
                "   → Implement those Given steps idempotently (they re-run for each scenario).",
                "   → Prefer a Before hook for shared programmatic setup (DB/state reset) when the project already uses hooks.",
            ])

        if steps_present:
            prompt_parts.extend([
                "",
                "⛔ DO NOT REDEFINE — these step patterns are already implemented in the target file.",
                "   Include them AS-IS in the output without changing their implementation:",
                *[f"  - {p}" for p in steps_present],
            ])

        if target_file:
            prompt_parts.extend(["", f"Target file: {target_file}"])
        if java_class_name:
            prompt_parts.extend(["", f"Required public class name: {java_class_name}"])
        if java_package_name:
            prompt_parts.extend(["", f"Required package declaration: package {java_package_name};"])
        if strategy_summary:
            prompt_parts.extend(["", "Planning strategy to follow:", strategy_summary])
        if warnings_summary:
            prompt_parts.extend(["", "Project-specific warnings to respect:"])
            prompt_parts.extend(f"- {warning}" for warning in warnings_summary if warning)

        # System code comes FIRST among context sections — LLM must see it before style hints.
        if has_system_code:
            system_code_block = self._compact_prompt_block(system_code, 3000)
            if system_code_same_language:
                system_code_header = "⚠️  System code — USE these exact APIs (do NOT mock, stub, or reinvent):"
            else:
                # SUT em OUTRA linguagem (ex.: app web JS sob teste Ruby): é REFERÊNCIA de
                # seletores/DOM/rotas/comportamento — não código a copiar. A saída sai na
                # linguagem-alvo, nunca na do SUT.
                system_code_header = (
                    f"⚠️  System under test — the app being exercised, in ITS OWN language "
                    f"(NOT {language}). Use it ONLY to ground real selectors/DOM/routes/behaviour; "
                    f"write your step definitions in {language} and never copy its language syntax."
                )
            prompt_parts.extend(["", system_code_header, system_code_block])

        if lang_summary:
            prompt_parts.extend(["", "Project language context:", lang_summary])
        if deps_summary:
            prompt_parts.extend(["", "Available dependencies/context:", deps_summary])
        if project_knowledge_summary:
            prompt_parts.extend(["", "Project knowledge:", project_knowledge_summary])
        if codebase_summary:
            prompt_parts.extend([
                "",
                "Project code, support files and environment (env.rb / hooks / World / config):",
                "REUSE what you see here — the configured driver/framework, the support setup and the existing "
                "helpers/World. Only the EXISTING STEP DEFINITIONS are style reference: do NOT copy their step "
                "patterns as new definitions, but DO adopt their imports, helper usage and framework calls.",
                "Relevant local code examples:",
                codebase_summary,
            ])
        if memory_summary:
            prompt_parts.extend(["", "Repository memory to avoid repeating known mistakes:", memory_summary])
        # (Removido) "Existing step definitions from this project": vinha de
        # plan.reference_step_definitions, montado a partir do gabarito original apagado
        # (step_definitions_files, eval-only). Injetá-lo vazaria a resposta.

        # Adicionar contexto RAG se disponível
        if rag_context:
            prompt_parts.extend([
                "",
                "RAG reference examples (approach reference — do NOT copy imports/APIs):",
                rag_context,
            ])
        
        prompt_parts.extend([
            "",
            "Feature file (complete):",
            plan.feature_content,
            "",
            f"Write the full {language} file now.",
        ])
        
        return "\n".join(prompt_parts)

    def _compact_prompt_block(self, text: Optional[str], max_chars: int) -> str:
        if not text:
            return ""
        compact = re.sub(r"\n{3,}", "\n\n", str(text).strip())
        return compact[:max_chars]

    def _lint_profile_block(self, plan: ExecutionPlan, language: str) -> str:
        """Bloco de lint do projeto (formatação + regra heredoc/JS). Best-effort.

        Religa o lint_profile — antes órfão — ao prompt: traz o limite concreto de
        `Layout/LineLength` e a regra 'JS só dentro de heredoc' que combate a
        contaminação JS→Ruby.
        """
        snapshot_path = getattr(plan, "snapshot_path", "") or ""
        if not snapshot_path:
            return ""
        target_file = getattr(plan, "target_file", "") or ""
        target_abs = str(Path(snapshot_path) / target_file) if target_file else None
        try:
            profile = infer_lint_profile(snapshot_path, language, target_file=target_abs)
            return profile.to_prompt_block()
        except Exception as exc:  # nunca quebra a geração por causa do lint
            log.debug(f"  (lint_profile indisponível: {exc})")
            return ""

    @staticmethod
    def _extract_api_symbols(system_code_summary: str) -> List[str]:
        """Extract exported function/class/const names from system code for explicit listing in prompt."""
        if is_no_system_code(system_code_summary):
            return []
        patterns = [
            r"export\s+(?:default\s+)?(?:async\s+)?(?:class|function\*?|const|let|var)\s+(\w{2,})",
            r"export\s*\{\s*([^}]+)\}",
            r"module\.exports\s*=\s*\{\s*([^}]+)\}",
            r"module\.exports\.(\w{2,})\s*=",
            r"public\s+(?:static\s+)?(?:class|void|String|int|boolean|Response|Object)\s+(\w{2,})\s*[\(\{]",
            r"def\s+([a-z_]\w{2,})\b",
        ]
        symbols: List[str] = []
        for pat in patterns:
            for m in re.finditer(pat, system_code_summary):
                raw = m.group(1)
                if "," in raw or " " in raw.strip():
                    for name in re.findall(r"\b([A-Za-z_]\w+)\b", raw):
                        if len(name) > 2 and name not in symbols and name[0].islower():
                            symbols.append(name)
                else:
                    name = raw.strip()
                    if name and len(name) > 2 and name not in symbols:
                        symbols.append(name)
        return symbols[:10]

    def _build_prefill(
        self,
        plan: ExecutionPlan,
        language: str,
        http_lib: str,
        assertion_lib: str
    ) -> str:
        """Constrói prefill inicial com imports/requires."""
        
        if language == "typescript":
            return self._build_typescript_prefill(plan, http_lib, assertion_lib)
        elif language == "javascript":
            return self._build_javascript_prefill(plan, http_lib, assertion_lib)
        elif language == "ruby":
            return self._build_ruby_prefill(plan, http_lib, assertion_lib)
        elif language == "java":
            return self._build_java_prefill(plan, http_lib, assertion_lib)
        else:
            return ""

    @staticmethod
    def _dedupe_lines(lines: List[str]) -> List[str]:
        seen = set()
        deduped: List[str] = []
        for line in lines:
            normalized = line.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(normalized)
        return deduped

    RUBY_FROZEN_STRING_LITERAL_RE = re.compile(r"^#\s*frozen_string_literal:\s*(true|false)\s*$")
    DEFAULT_RUBY_FROZEN_STRING_LITERAL = "# frozen_string_literal: true"

    def _project_import_prefill(self, plan: ExecutionPlan, language: str) -> List[str]:
        project_knowledge = getattr(plan, "project_knowledge", None)
        if project_knowledge is None:
            return []

        imports = getattr(project_knowledge, "common_imports", []) or []
        filtered: List[str] = []
        for raw_line in imports:
            line = raw_line.strip()
            if not line or len(line) > 240:
                continue
            if language in ("typescript", "javascript"):
                if line.startswith("import ") or "require(" in line:
                    filtered.append(line if not line.startswith("import ") or line.endswith(";") else f"{line};")
            elif language == "ruby":
                if (
                    line.startswith("require ")
                    or line.startswith("require_relative ")
                    or self.RUBY_FROZEN_STRING_LITERAL_RE.match(line)
                ):
                    filtered.append(line)
            elif language == "java":
                if line.startswith("import "):
                    filtered.append(line if line.endswith(";") else f"{line};")
        return self._dedupe_lines(filtered)[:6]

    def _normalize_ruby_prefill(self, lines: List[str]) -> List[str]:
        """Garante diretiva Ruby consistente na primeira linha do arquivo."""
        normalized: List[str] = []
        frozen_literal_comment: Optional[str] = None

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue
            if self.RUBY_FROZEN_STRING_LITERAL_RE.match(line):
                if frozen_literal_comment is None:
                    frozen_literal_comment = line
                continue
            normalized.append(line)

        return [
            frozen_literal_comment or self.DEFAULT_RUBY_FROZEN_STRING_LITERAL,
            *normalized,
        ]

    def _build_typescript_prefill(self, plan: ExecutionPlan, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para TypeScript."""
        project_imports = self._project_import_prefill(plan, "typescript")
        if project_imports:
            return "\n".join(project_imports + [""])

        lines = ["import { Given, When, Then } from '@cucumber/cucumber';"]
        
        if http_lib == "axios":
            lines.append("import axios from 'axios';")
        elif http_lib == "supertest":
            lines.append("import request from 'supertest';")
        elif http_lib == "node-fetch":
            lines.append("import fetch from 'node-fetch';")
        
        if assertion_lib == "chai":
            lines.append("import { expect } from 'chai';")
        elif assertion_lib == "assert":
            lines.append("import * as assert from 'assert';")
        
        return "\n".join(lines + [""])
    
    def _build_javascript_prefill(self, plan: ExecutionPlan, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para JavaScript (detecta ES6 vs CommonJS)."""
        repo_path = Path(plan.snapshot_path)
        module_type = self._detect_module_type(repo_path)
        project_imports = self._project_import_prefill(plan, "javascript")
        if project_imports:
            return "\n".join(project_imports + [""])
        
        lines = []
        
        if module_type == "esm":
            lines.append("import { Given, When, Then } from '@cucumber/cucumber';")
            
            if http_lib == "axios":
                lines.append("import axios from 'axios';")
            elif http_lib == "supertest":
                lines.append("import request from 'supertest';")
            
            if assertion_lib == "chai":
                lines.append("import { expect } from 'chai';")
        else:  # CommonJS
            lines.append("const { Given, When, Then } = require('@cucumber/cucumber');")
            
            if http_lib == "axios":
                lines.append("const axios = require('axios');")
            elif http_lib == "supertest":
                lines.append("const request = require('supertest');")
            
            if assertion_lib == "chai":
                lines.append("const { expect } = require('chai');")
        return "\n".join(lines + [""])
    
    def _build_ruby_prefill(self, plan: ExecutionPlan, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para Ruby."""
        project_imports = self._project_import_prefill(plan, "ruby")
        if project_imports:
            return "\n".join(self._normalize_ruby_prefill(project_imports) + [""])

        lines = []
        
        if http_lib == "httparty":
            lines.append("require 'httparty'")
        elif http_lib == "rest-client":
            lines.append("require 'rest-client'")
        elif http_lib == "faraday":
            lines.append("require 'faraday'")
        
        return "\n".join(self._normalize_ruby_prefill(lines) + [""])
    
    def _build_java_prefill(self, plan: ExecutionPlan, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para Java."""
        lines = []
        class_name = self._expected_java_class_name(plan)
        package_name = infer_java_package_from_target_file(getattr(plan, "target_file", "") or "")
        project_imports = self._project_import_prefill(plan, "java")

        if package_name:
            lines.extend([f"package {package_name};", ""])

        imports = list(project_imports)
        imports.extend([
            "import io.cucumber.java.en.Given;",
            "import io.cucumber.java.en.When;",
            "import io.cucumber.java.en.Then;",
        ])

        if http_lib == "rest-assured":
            imports.append("import static io.restassured.RestAssured.*;")
        elif http_lib == "okhttp":
            imports.append("import okhttp3.*;")

        assertion = (assertion_lib or "").lower()
        if assertion == "junit5":
            imports.append("import static org.junit.jupiter.api.Assertions.*;")
        elif assertion == "junit4":
            imports.append("import static org.junit.Assert.*;")
        elif assertion == "testng":
            imports.append("import static org.testng.Assert.*;")

        lines.extend(self._dedupe_lines(imports))
        lines.append("")
        lines.append(f"public class {class_name} {{")
        lines.append("")

        return "\n".join(lines)
    
    def _extract_dependencies(self, repo_path: Path, language: str) -> List:
        """Extrai dependências do projeto."""
        return self.dep_extractor.extract(repo_path, language)
    
    def _detect_http_library(self, deps: List, language: str) -> str:
        """Detecta biblioteca HTTP baseado nas dependências."""
        dep_names = " ".join(d.name.lower() for d in deps)
        
        if language in ("typescript", "javascript"):
            if "axios" in dep_names:
                return "axios"
            elif "supertest" in dep_names:
                return "supertest"
            elif "node-fetch" in dep_names:
                return "node-fetch"
            else:
                return "fetch"
        
        elif language == "ruby":
            if "httparty" in dep_names:
                return "httparty"
            elif "rest-client" in dep_names or "rest_client" in dep_names:
                return "rest-client"
            elif "faraday" in dep_names:
                return "faraday"
            else:
                return "net/http"
        
        elif language == "java":
            if "rest-assured" in dep_names or "restassured" in dep_names:
                return "rest-assured"
            elif "okhttp" in dep_names:
                return "okhttp"
            else:
                return "httpclient"
        
        return "unknown"
    
    def _detect_assertion_library(self, deps: List, language: str) -> str:
        """Detecta biblioteca de assertions."""
        dep_names = " ".join(d.name.lower() for d in deps)
        
        if language in ("typescript", "javascript"):
            if "chai" in dep_names:
                return "chai"
            elif "jest" in dep_names:
                return "jest"
            else:
                return "assert"
        
        elif language == "ruby":
            if "rspec" in dep_names:
                return "rspec"
            elif "minitest" in dep_names:
                return "minitest"
            else:
                return "test-unit"
        
        elif language == "java":
            if "junit-jupiter" in dep_names or "junit5" in dep_names:
                return "junit5"
            elif "junit" in dep_names:
                return "junit4"
            elif "testng" in dep_names:
                return "testng"
            else:
                return "junit5"
        
        return "unknown"
    
    def _detect_module_type(self, repo_path: Path) -> str:
        """Detecta se projeto Node.js usa ES6 modules ou CommonJS."""
        package_json = repo_path / "package.json"
        
        if package_json.exists():
            try:
                with open(package_json) as f:
                    data = json.load(f)
                    if data.get("type") == "module":
                        return "esm"
            except Exception:
                pass
        
        return "commonjs"
    
    def _clean_response(self, response: str, language: str) -> str:
        """Remove markdown blocks e artefatos da resposta."""
        # Remove markdown code blocks
        response = re.sub(r"```(?:typescript|javascript|ruby|java|ts|js|rb)?\n?", "", response)
        response = re.sub(r"```\n?", "", response)
        response = response.replace(CODE_START_MARKER, "").replace(CODE_END_MARKER, "")
        
        # Remove explicações em português/inglês no início
        lines = response.split("\n")
        cleaned_lines = []
        code_started = False
        
        for line in lines:
            # Detecta início de código
            if not code_started:
                # Linhas de código típicas
                if language in ("typescript", "javascript"):
                    if any(kw in line for kw in ["import", "const", "let", "Given", "When", "Then"]):
                        code_started = True
                elif language == "ruby":
                    stripped = line.strip()
                    if (
                        stripped.startswith("# frozen_string_literal:")
                        or stripped.startswith("#!")
                        or any(kw in line for kw in ["require", "Given", "When", "Then", "@"])
                    ):
                        code_started = True
                elif language == "java":
                    stripped = line.strip()
                    if (
                        stripped.startswith("package ")
                        or any(kw in line for kw in ["import", "public", "@Given", "@When", "@Then"])
                    ):
                        code_started = True
            
            if code_started:
                cleaned_lines.append(line)
        
        return "\n".join(cleaned_lines) if cleaned_lines else response

    def _count_step_definitions(self, code: str, language: str) -> int:
        if language in ("typescript", "javascript"):
            return len(re.findall(r"\b(?:Given|When|Then|And|But|defineStep)\s*\(", code))
        if language == "ruby":
            return len(
                re.findall(
                    r"^\s*(?:Given|When|Then|And|But)\b.*\bdo\b",
                    code,
                    flags=re.MULTILINE,
                )
            )
        if language == "java":
            return len(re.findall(r"^\s*@(?:Given|When|Then|And|But)\s*\(", code, flags=re.MULTILINE))
        return 0

    def _count_step_mentions(self, code: str, plan: ExecutionPlan) -> int:
        code_lower = code.lower()
        mentions = 0
        for raw_step in plan.steps_to_implement or []:
            normalized = strip_step_attachment(raw_step)
            if not normalized:
                continue
            normalized = re.sub(r"^(given|when|then|and|but)\s+", "", normalized, flags=re.IGNORECASE)
            normalized = normalized.replace("{string}", "").replace("{int}", "").strip()
            if len(normalized) < 4:
                continue
            if normalized.lower() in code_lower:
                mentions += 1
        return mentions

    def _extract_step_patterns(self, code: str, language: str) -> List[str]:
        return core_extract_step_patterns(code, language)

    def _step_pattern_matches(self, expected_step: str, step_pattern: str) -> bool:
        return core_step_pattern_matches(expected_step, step_pattern)

    @staticmethod
    def _normalized_pattern_key(pattern: str) -> str:
        pattern = re.sub(r"^(given|when|then|and|but)\s+", "", pattern or "", flags=re.IGNORECASE)
        pattern = pattern.lstrip("^").rstrip("$")
        return re.sub(r"\s+", " ", pattern.strip()).lower()

    def _count_covered_expected_steps(self, code: str, language: str, plan: ExecutionPlan) -> int:
        coverage = compute_step_coverage(plan.steps_to_implement or [], code, language)
        return int(coverage.get("covered_steps", 0) or 0)

    @staticmethod
    def _strip_comments_for_body_check(body: str, language: str) -> str:
        cleaned = body or ""
        if language in ("typescript", "javascript", "nodejs", "java"):
            cleaned = re.sub(r"/\*[\s\S]*?\*/", "", cleaned)
            cleaned = re.sub(r"//.*", "", cleaned)
        elif language == "ruby":
            cleaned = re.sub(r"^\s*#.*$", "", cleaned, flags=re.MULTILINE)
        return cleaned.strip()

    def _empty_step_body_count(self, code: str, language: str) -> int:
        lang = (language or "").lower()
        bodies: List[str] = []
        if lang in ("typescript", "javascript", "nodejs"):
            patterns = [
                re.compile(
                    r"\b(?:Given|When|Then|And|But|defineStep)\s*\([^;]*?"
                    r"(?:async\s+)?function\s*(?:\([^)]*\))?\s*\{(?P<body>[^{}]*)\}\s*\)",
                    re.DOTALL,
                ),
                re.compile(
                    r"\b(?:Given|When|Then|And|But|defineStep)\s*\([^;]*?"
                    r"=>\s*\{(?P<body>[^{}]*)\}\s*\)",
                    re.DOTALL,
                ),
            ]
            for pattern in patterns:
                bodies.extend(match.group("body") for match in pattern.finditer(code or ""))
        elif lang == "ruby":
            ruby_re = re.compile(
                r"^\s*(?:Given|When|Then|And|But)\b.*?\bdo(?:\s*\|[^|]*\|)?\s*\n(?P<body>.*?)^\s*end\b",
                re.DOTALL | re.MULTILINE,
            )
            bodies.extend(match.group("body") for match in ruby_re.finditer(code or ""))
        elif lang == "java":
            java_re = re.compile(
                r"^\s*@(?:Given|When|Then|And|But)\s*\([^\n]+\)\s*"
                r"(?:public|private|protected)?\s*[\w<>\[\], ?]+\s+\w+\s*\([^)]*\)\s*\{(?P<body>[^{}]*)\}",
                re.DOTALL | re.MULTILINE,
            )
            bodies.extend(match.group("body") for match in java_re.finditer(code or ""))

        return sum(
            1
            for body in bodies
            if not self._strip_comments_for_body_check(body, lang)
        )

    def _split_step_keyword_and_pattern(self, raw_step: str) -> tuple[str, str]:
        match = re.match(r"^\s*(Given|When|Then|And|But)\s+(.+)\s*$", raw_step or "", re.IGNORECASE)
        if not match:
            return "Given", (raw_step or "").strip()
        keyword = match.group(1).capitalize()
        pattern = match.group(2).strip()
        return keyword, pattern

    def _typescript_param_list(self, pattern: str) -> str:
        placeholders = re.findall(r"\{([^}]+)\}", pattern or "")
        if not placeholders:
            return ""
        params: List[str] = []
        for idx, placeholder in enumerate(placeholders, 1):
            normalized = placeholder.strip().lower()
            param_type = "number" if normalized in ("int", "float", "double", "number") else "string"
            params.append(f"p{idx}: {param_type}")
        return ", ".join(params)

    @staticmethod
    def _step_attachment_kind(raw_step: str) -> Optional[str]:
        match = re.search(r"\s+\[(DataTable|DocString)\]\s*$", raw_step or "", re.IGNORECASE)
        return match.group(1).lower() if match else None

    def _javascript_param_names(self, pattern: str, attachment_kind: Optional[str] = None) -> str:
        typed_params = self._typescript_param_list(pattern)
        names: List[str] = []
        if typed_params:
            names.extend(p.split(":")[0].strip() for p in typed_params.split(",") if p.strip())
        if attachment_kind == "docstring":
            names.append("docString")
        elif attachment_kind == "datatable":
            names.append("dataTable")
        return ", ".join(names)

    def _synthesize_minimal_steps_file(self, plan: ExecutionPlan, language: str) -> str:
        """
        Fallback determinístico para evitar hard-failure quando o LLM não retorna código útil.
        Gera um arquivo mínimo, sintaticamente válido, com 1 step definition por step esperado.
        """
        expected_steps = plan.steps_to_implement or []
        if not expected_steps:
            return ""

        if language in ("typescript", "javascript", "nodejs"):
            if language == "typescript":
                lines = ["import { Given, When, Then, And, But } from '@cucumber/cucumber';", ""]
            else:
                lines = ["const { Given, When, Then, And, But } = require('@cucumber/cucumber');", ""]
            seen_patterns: set = set()
            for raw_step in expected_steps:
                attachment_kind = self._step_attachment_kind(raw_step)
                raw_step_clean = strip_step_attachment(raw_step)
                keyword, pattern = self._split_step_keyword_and_pattern(raw_step_clean)
                # Deduplicate: skip if this exact pattern text was already generated
                pattern_key = pattern.lower().strip()
                if pattern_key in seen_patterns:
                    continue
                seen_patterns.add(pattern_key)
                serialized_pattern = json.dumps(pattern, ensure_ascii=False)
                if language == "typescript":
                    params = self._typescript_param_list(pattern)
                    attachment_param = None
                    if attachment_kind == "docstring":
                        attachment_param = "docString: string"
                    elif attachment_kind == "datatable":
                        attachment_param = "dataTable: any"
                    if attachment_param:
                        params = ", ".join(p for p in [params, attachment_param] if p)
                    signature = f"({params})" if params else "()"
                else:
                    params = self._javascript_param_names(pattern, attachment_kind)
                    signature = f"({params})" if params else "()"
                lines.append(f"{keyword}({serialized_pattern}, async function {signature} {{")
                lines.append("});")
                lines.append("")
            return "\n".join(lines).rstrip() + "\n"

        if language == "ruby":
            lines: List[str] = []
            seen_patterns_ruby: set = set()
            # Cucumber-Ruby não expõe métodos And/But. And/But herdam o keyword primário
            # (Given/When/Then) do step anterior — mapeamos para não gerar `And(...) do`
            # inválido, que falharia em runtime.
            last_primary_keyword = "Given"
            for raw_step in expected_steps:
                attachment_kind = self._step_attachment_kind(raw_step)
                raw_step_clean = strip_step_attachment(raw_step)
                keyword, pattern = self._split_step_keyword_and_pattern(raw_step_clean)
                if keyword in ("And", "But"):
                    keyword = last_primary_keyword
                else:
                    last_primary_keyword = keyword
                pattern_key = pattern.lower().strip()
                if pattern_key in seen_patterns_ruby:
                    continue
                seen_patterns_ruby.add(pattern_key)
                escaped = pattern.replace("\\", "\\\\").replace("'", "\\'")
                if attachment_kind == "docstring":
                    lines.append(f"{keyword}('{escaped}') do |doc_string|")
                elif attachment_kind == "datatable":
                    lines.append(f"{keyword}('{escaped}') do |data_table|")
                else:
                    lines.append(f"{keyword}('{escaped}') do")
                lines.append("end")
                lines.append("")
            return "\n".join(lines).rstrip() + "\n"

        return ""

    def _ensure_generation_not_truncated(self, code: str, language: str, plan: ExecutionPlan) -> None:
        coverage = compute_step_coverage(plan.steps_to_implement or [], code, language)
        expected_steps = int(coverage.get("expected_steps", 0) or 0)
        detected_defs = int(coverage.get("detected_step_definitions", 0) or 0)
        covered_steps = int(coverage.get("covered_steps", 0) or 0)
        extracted_patterns = coverage.get("extracted_patterns") or []
        ambiguous_step_count = int(coverage.get("ambiguous_step_count", 0) or 0)

        if ambiguous_step_count:
            ambiguous_steps = coverage.get("ambiguous_steps") or []
            details = []
            for item in ambiguous_steps[:3]:
                step = item.get("step", "")
                patterns = item.get("matching_patterns", [])
                details.append(f"{step!r} matches {patterns!r}")
            raise ValueError(
                "ambiguous step definitions detected "
                f"({ambiguous_step_count} step(s) with multiple matches): "
                f"{'; '.join(details)}. "
                f"{self._step_ambiguity_guidance(language)}"
            )

        # Catch duplicate step definitions even when they aren't in the expected list
        duplicate_pattern_count = int(coverage.get("duplicate_pattern_count", 0) or 0)
        if duplicate_pattern_count:
            raise ValueError(
                "duplicate step definitions detected "
                f"({duplicate_pattern_count} pattern(s) defined more than once)"
            )

        if expected_steps > 0 and covered_steps != expected_steps:
            missing = coverage.get("missing_steps") or []
            log.warning(
                "  ⚠️  Step coverage mismatch: "
                f"detected={detected_defs}, covered={covered_steps}/{expected_steps}, "
                f"extracted_patterns={extracted_patterns[:6]}"
            )
            if missing:
                log.warning(f"  ⚠️  Uncovered steps: {missing[:5]}")
            raise ValueError(
                "step definition count/coverage mismatch "
                f"({detected_defs} step(s) detected, {covered_steps}/{expected_steps} covered, "
                f"expected {expected_steps}) — "
                f"uncovered steps: {missing[:3]}"
            )

        protected_patterns = {
            self._normalized_pattern_key(pattern)
            for pattern in (getattr(plan, "steps_present_in_target_file", None) or [])
            if pattern
        }
        extra_patterns = []
        for pattern in extracted_patterns:
            if any(self._step_pattern_matches(step, pattern) for step in (plan.steps_to_implement or [])):
                continue
            if self._normalized_pattern_key(pattern) in protected_patterns:
                continue
            extra_patterns.append(pattern)
        if expected_steps > 0 and extra_patterns:
            raise ValueError(
                "step definitions are out of scope "
                f"({detected_defs} step(s) detected, {covered_steps}/{expected_steps} covered, "
                f"expected {expected_steps}) — "
                f"extra patterns: {extra_patterns[:3]}"
            )

        empty_body_count = self._empty_step_body_count(code, language)
        if empty_body_count:
            raise ValueError(
                "step definitions have no executable implementation "
                f"({empty_body_count} empty body/bodies detected)"
            )

        # Em BDD, detected_defs pode ser menor que expected_steps porque um step
        # parametrizado cobre múltiplos concretos. O inverso só é aceito quando
        # os patterns adicionais pertencem ao arquivo alvo já protegido.

        last_nonempty = ""
        for line in reversed(code.splitlines()):
            if line.strip():
                last_nonempty = line.rstrip()
                break
        if last_nonempty.endswith(("=", ":", ",", "(", "{", "[")):
            raise ValueError("code appears truncated at the end of the file")

    def _generate_relaxed_fallback(
        self,
        plan: ExecutionPlan,
        language: str,
        rag_context: Optional[str],
        primary_error: Optional[str],
    ) -> Optional[str]:
        """Última tentativa com prompt mínimo para evitar falso negativo do gate inicial."""
        log.warning(f"  ⚠️  UnifiedStepsAgent fallback relaxado acionado: {primary_error}")

        steps_list = "\n".join(f"- {s}" for s in (plan.steps_to_implement or []))
        rag_section = f"\n\n## Similar examples\n{rag_context}\n" if rag_context else ""
        prompt = f"""\
Generate a COMPLETE {language} Cucumber step-definitions file.

Mandatory requirements:
1. Implement all step patterns below with executable code
2. Reuse a parameterized step definition only when it correctly covers multiple listed steps
3. Avoid overlapping step definitions; each concrete feature step must resolve to exactly one implementation
4. {self._step_ambiguity_guidance(language)}
5. Keep imports/requires compatible with project dependencies
6. Return raw code only, with no markdown fences and no code markers
7. Do not return explanations
8. For API/HTTP scenarios, do not simulate the app, responses, auth, or fixtures with local arrays/in-memory stores/fake tokens; call the real project app/server and helpers.

Required step patterns:
{steps_list}
{rag_section}
"""

        fallback_system_prompt = self._build_system_prompt(language, [])
        artifact_id = self.record_prompt_artifact(
            kind="generation_relaxed_fallback",
            system_prompt=fallback_system_prompt,
            user_prompt=prompt,
            metadata={
                "language": language,
                "scenario_name": getattr(plan, "scenario_name", ""),
                "primary_error": primary_error or "",
                "steps_count": len(plan.steps_to_implement or []),
            },
        )
        raw = self._invoke_generation_llm(fallback_system_prompt, prompt)
        self.record_prompt_response(artifact_id, raw)

        raw_text = raw if isinstance(raw, str) else str(raw or "")
        recovered = "" if is_conversational_response(raw_text) else sanitize_code_artifacts(extract_code(raw_text))
        if not recovered.strip():
            log.warning("  ⚠️  Fallback relaxado não retornou código executável.")
            return None

        detected_defs = self._count_step_definitions(recovered, language)
        mentioned_steps = self._count_step_mentions(recovered, plan)
        if detected_defs == 0 and mentioned_steps == 0:
            log.warning("  ⚠️  Fallback relaxado retornou código sem step definitions.")
            return None

        try:
            self._ensure_generation_not_truncated(recovered, language, plan)
        except ValueError as val_err:
            log.warning(f"  ⚠️  Fallback relaxado falhou na validação: {val_err}")
            return None
        try:
            self._validate_generated_code(recovered, language, plan)
        except ValueError as val_err:
            log.warning(f"  ⚠️  Fallback relaxado falhou na validação local: {val_err}")
            return None
        log.info(
            f"  ✅ UnifiedStepsAgent fallback relaxado gerou {len(recovered.splitlines())} linhas "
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
    ) -> str | tuple[str, dict]:
        """Apply CorrectionAgent patch formats without routing through another generator."""
        if diffs and search_replace_edits:
            raise ValueError("Provide only one patch type per call (diffs OR search_replace_edits)")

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

    def _validate_java_target_class_name(self, code: str, plan: ExecutionPlan) -> None:
        expected_class_name = self._expected_java_class_name(plan)
        match = re.search(
            r"^\s*public\s+(?:final\s+|abstract\s+)*class\s+([A-Za-z_]\w*)\b",
            code,
            flags=re.MULTILINE,
        )
        if not match:
            raise ValueError(
                f"target Java file requires `public class {expected_class_name}` "
                f"(derived from {getattr(plan, 'target_file', 'target_file')})"
            )

        actual_class_name = match.group(1)
        if actual_class_name != expected_class_name:
            raise ValueError(
                f"Java class name mismatch: expected `{expected_class_name}`, "
                f"found `{actual_class_name}`"
            )

    def _validate_java_target_package(self, code: str, plan: ExecutionPlan) -> None:
        expected_package = infer_java_package_from_target_file(getattr(plan, "target_file", "") or "")
        if not expected_package:
            return

        match = re.search(
            r"^\s*package\s+([A-Za-z_][\w.]*)\s*;",
            code,
            flags=re.MULTILINE,
        )
        if not match:
            raise ValueError(
                f"target Java file requires `package {expected_package};` "
                f"(derived from {getattr(plan, 'target_file', 'target_file')})"
            )

        actual_package = match.group(1)
        if actual_package != expected_package:
            raise ValueError(
                f"Java package mismatch: expected `{expected_package}`, "
                f"found `{actual_package}`"
            )
    
    @staticmethod
    def _check_mock_usage(code: str, plan: ExecutionPlan, language: str) -> None:
        """Raise ValueError if code uses mock/stub patterns when system code APIs are available."""
        system_code = getattr(plan, "system_code_summary", "") or ""
        if is_no_system_code(system_code):
            return
        mock_patterns_by_lang: Dict[str, List[str]] = {
            "typescript": [
                r"\bjest\.fn\s*\(\)",
                r"\bjest\.mock\s*\(",
                r"\bsinon\.stub\s*\(",
                r"\bsinon\.spy\s*\(",
            ],
            "javascript": [
                r"\bjest\.fn\s*\(\)",
                r"\bjest\.mock\s*\(",
                r"\bsinon\.stub\s*\(",
            ],
        }
        for pattern in mock_patterns_by_lang.get(language, []):
            if re.search(pattern, code):
                raise ValueError(
                    f"generated mock/stub usage ({pattern[:40]!r}) while system code is available — "
                    "use the real system APIs"
                )

    @staticmethod
    def _looks_like_api_scenario(plan: ExecutionPlan) -> bool:
        text = "\n".join(filter(None, [
            getattr(plan, "feature_content", "") or "",
            getattr(plan, "scenario_name", "") or "",
            "\n".join(getattr(plan, "steps_to_implement", []) or []),
        ]))
        if feature_uses_http(text):
            return True
        return bool(re.search(
            r"\b(?:api|endpoint|request|response|status code|authenticated|GET|POST|PUT|PATCH|DELETE)\b|/api/",
            text,
            re.IGNORECASE,
        ))

    def _should_require_repo_tool_grounding(self, plan: ExecutionPlan, language: str) -> bool:
        if language not in {"javascript", "typescript", "nodejs"}:
            return False
        cap = getattr(self, "capabilities", None)
        if cap is not None and not bool(getattr(cap, "supports_tools", False)):
            return False
        if not (getattr(plan, "snapshot_path", "") or getattr(plan, "target_file", "")):
            return False
        return self._looks_like_api_scenario(plan)

    @staticmethod
    def _check_low_fidelity_api_fake_usage(code: str, plan: ExecutionPlan, language: str) -> None:
        """Reject API step files that replace the real SUT with local simulation."""
        if language not in {"javascript", "typescript", "nodejs"}:
            return
        system_code = getattr(plan, "system_code_summary", "") or ""
        if is_no_system_code(system_code):
            return
        if not UnifiedStepsAgent._looks_like_api_scenario(plan):
            return

        hits = node_low_fidelity_sut_fake_hits(code)
        if not hits:
            return
        strong_hits = [
            desc for desc, _line, _pattern in hits
            if any(marker in desc for marker in (
                "local Express app",
                "simulated/in-memory system under test",
                "local memory instead of the real app state",
                "fabricates an HTTP response object",
            ))
        ]
        if not strong_hits and len(hits) < 2:
            return

        details = ", ".join(
            f"L{line}: {desc}" for desc, line, _pattern in hits[:4]
        )
        raise ValueError(
            "JS/TS candidate replaces the real system with local simulation "
            f"({details}). Use the project's real app/server, fixtures, and auth helpers."
        )

    def _validate_generated_code(self, code: str, language: str, plan: ExecutionPlan) -> None:
        """
        Valida o código gerado sem bloquear cedo demais.

        O gate pré-execução é a autoridade final para sintaxe/coverage/compilação.
        Aqui mantemos apenas sinais críticos o bastante para invalidar a resposta
        imediatamente, como contaminação evidente de linguagem.
        """

        validation_result = validate_code(code, language)
        syntax_errors = [i for i in validation_result["issues"] if i.severity == ValidationSeverity.ERROR]

        if syntax_errors:
            log.warning(f"  ⚠️  Validação local encontrou {len(syntax_errors)} erro(s) de sintaxe: {validation_result['summary']}")
            for issue in syntax_errors[:5]:
                line = f"L{issue.line}" if getattr(issue, "line", None) else "L?"
                log.warning(f"     • {line}: {issue.message}")
        else:
            log.info(f"  ✅ Código {language} validado")

        # Cross-contamination ainda é bloqueante: normalmente indica saída na linguagem errada.
        self._check_language_contamination(code, language)
        try:
            self._check_mock_usage(code, plan, language)
        except ValueError as mock_err:
            log.warning(f"  ⚠️  Mock detectado com system code disponível: {mock_err}")
            raise
        try:
            self._check_low_fidelity_api_fake_usage(code, plan, language)
        except ValueError as fake_err:
            log.warning(f"  ⚠️  SUT fake/local detectado: {fake_err}")
            raise
        if language == "java":
            self._validate_java_target_package(code, plan)
            self._validate_java_target_class_name(code, plan)

        coverage = compute_step_coverage(plan.steps_to_implement or [], code, language)
        expected = int(coverage.get("expected_steps", 0) or 0)
        covered = int(coverage.get("covered_steps", 0) or 0)
        ambiguous = int(coverage.get("ambiguous_step_count", 0) or 0)
        detected_defs = int(coverage.get("detected_step_definitions", 0) or 0)

        if expected > 0 and covered != expected:
            log.warning(
                "  ⚠️  Preliminary coverage mismatch: "
                f"detected={detected_defs}, covered={covered}/{expected}, "
                f"extracted_patterns={coverage.get('extracted_patterns', [])[:6]}"
            )

        if ambiguous:
            log.warning(
                "  ⚠️  Potentially ambiguous step definitions: "
                f"{ambiguous} step(s) with multiple matches"
            )
    
    def _check_language_contamination(self, code: str, expected_language: str) -> None:
        """Verifica se código contém sintaxe de linguagem errada."""
        
        contamination_found = False
        
        # Inspeciona apenas CÓDIGO real: strings/comentários mascarados. Assim, JS
        # embutido numa string Ruby (page.execute_script("const x = ..."), muito comum
        # com Capybara/Selenium) não é confundido com contaminação de linguagem.
        scan = mask_strings_and_comments(code, expected_language)

        if expected_language == "ruby":
            # Ruby não deve ter sintaxe JS/TS/Java
            if re.search(r'\bimport\s+{', scan) or re.search(r'\bfrom\s+[\'"]@cucumber', scan):
                log.error("  ❌ CONTAMINAÇÃO: Código Ruby contém imports TypeScript/JavaScript!")
                contamination_found = True
            if re.search(r'\bconst\s+\w+\s*=', scan) or re.search(r'\blet\s+\w+\s*=', scan):
                log.error("  ❌ CONTAMINAÇÃO: Código Ruby contém 'const'/'let' do JavaScript!")
                contamination_found = True
            if re.search(r'@Given\(', scan) or re.search(r'public\s+void', scan):
                log.error("  ❌ CONTAMINAÇÃO: Código Ruby contém sintaxe Java!")
                contamination_found = True

        elif expected_language in ("typescript", "javascript"):
            # JS/TS não deve ter sintaxe Ruby/Java
            if re.search(r'\bdo\s+\|', scan) or re.search(r'\bend\s*$', scan, re.MULTILINE):
                log.error("  ❌ CONTAMINAÇÃO: Código JS/TS contém blocos Ruby!")
                contamination_found = True
            if re.search(r'@Given\(', scan) and not re.search(r'import.*@cucumber', code):
                log.error("  ❌ CONTAMINAÇÃO: Código JS/TS contém anotações Java!")
                contamination_found = True

        elif expected_language == "java":
            # Java não deve ter sintaxe TS/JS/Ruby
            if re.search(r'import\s+{.*}\s+from', scan):
                log.error("  ❌ CONTAMINAÇÃO: Código Java contém imports ES6!")
                contamination_found = True
            if re.search(r'\bdo\s+\|', scan):
                log.error("  ❌ CONTAMINAÇÃO: Código Java contém blocos Ruby!")
                contamination_found = True

        if contamination_found:
            raise ValueError(f"wrong-language syntax detected in generated code ({expected_language})")

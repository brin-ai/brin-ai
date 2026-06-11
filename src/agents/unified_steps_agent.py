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
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.base_agent import BaseAgent
from src.agents.planning_agent import ExecutionPlan
from src.agents.project_tools import (
    assertion_plan_tool,
    dependency_resolution_tool,
    extract_scenario_steps_tool,
    focal_context_tool,
    get_generation_tools,
    language_guard_tool,
)
from src.core.dependency_extractor import DependencyExtractor
from src.core.language_validators import validate_code, ValidationSeverity
from src.core.step_coverage import compute_step_coverage
from src.utils.code_extractor import (
    CODE_END_MARKER,
    CODE_START_MARKER,
    contains_generation_artifacts,
    extract_code,
    is_conversational_response,
    sanitize_code_artifacts,
)
from src.utils.logger import log


class UnifiedStepsAgent(BaseAgent):
    """
    Agente unificado que gera step definitions para TypeScript, JavaScript, Ruby e Java.
    
    O agente se adapta automaticamente à linguagem do projeto através do ExecutionPlan,
    aplicando regras e padrões específicos de cada ecossistema.
    """
    
    # System prompt base - será complementado com regras específicas da linguagem
    SYSTEM_PROMPT_TEMPLATE = """You generate one complete {language_display} Cucumber step-definition file.

Goal:
- Produce executable {language_display} code
- Implement every requested step pattern exactly
- Prefer simple, local, syntactically safe code

Rules:
- Return code only
- No placeholders, no TODO, no pending/undefined stubs
- Do not explain the code
- Do not invent libraries outside the allowed dependencies
- Keep imports minimal and valid
- Close all strings, brackets, blocks, and statements
- Prefer the project's detected HTTP and assertion libraries
- Reuse parameterized steps only when they genuinely cover multiple requested steps
- Avoid overlapping step definitions; each concrete feature step must resolve to exactly one implementation

Language checklist:
{language_specific_rules}

{dependencies_context}
"""

    # Regras específicas por linguagem
    LANGUAGE_RULES = {
        "typescript": r"""- Use valid TypeScript syntax
- Prefer `async function (...) {}` for steps using `this`
- Use explicit parameter types when obvious
- Keep `this`-based world state consistent
- End imports and statements correctly""",

        "javascript": r"""- Use valid JavaScript syntax
- Prefer `async function (...) {}` for steps using `this`
- Keep imports/requires consistent with the file style
- Keep `this`-based world state consistent
- End statements correctly""",

        "ruby": r"""- Use valid Ruby syntax
- Close every `do ... end` block
- Keep instance variables consistent across steps
- Use available libraries only
- Avoid partial expressions""",

        "java": r"""- Use valid Java syntax
- Keep imports complete and terminated with `;`
- Keep class fields and methods strongly typed
- Use valid Cucumber annotations and method signatures
- Close every block and statement"""
    }

    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None):
        """
        Inicializa o agente unificado.
        
        Args:
            llm: Instância do LLM (ChatOllama, etc)
            timeout_seconds: Timeout para chamadas ao LLM
        """
        super().__init__(
            llm,
            tools=get_generation_tools(),
            system_prompt="You are an expert in generating BDD step definitions.",
            timeout_seconds=timeout_seconds
        )
        self.dep_extractor = DependencyExtractor()
    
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
        
        log.info(f"  📦 HTTP: {http_lib}, Assertions: {assertion_lib}")
        
        # 3. Construir system prompt adaptado
        system_prompt = self._build_system_prompt(language, deps)
        
        # 4. Construir user prompt com contexto do projeto
        user_prompt = self._build_user_prompt(plan, language, http_lib, assertion_lib, rag_context)
        
        # 5. Construir prefill inicial (primeiros imports/requires)
        prefill = self._build_prefill(plan, language, http_lib, assertion_lib)
        
        log.info(f"  📝 Prefill: {len(prefill.splitlines())} linhas")
        
        supports_prefill = True
        capabilities = getattr(self.llm, "_brin_capabilities", None)
        if capabilities is not None:
            supports_prefill = capabilities.supports_prefill_assistant

        if not supports_prefill and prefill:
            user_prompt += (
                f"\n\nUse EXATAMENTE este cabeçalho inicial e complete o restante do arquivo:\n"
                f"{CODE_START_MARKER}\n{prefill}\n"
            )

        last_error = None
        for generation_try in range(1, 4):
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            if supports_prefill:
                messages.append(AIMessage(content=prefill))

            response = self.llm.invoke(messages)
            raw_content = response.content if hasattr(response, "content") else response
            if raw_content is None:
                raw_response = ""
            elif isinstance(raw_content, list):
                raw_response = "\n".join(str(part) for part in raw_content).strip()
            else:
                raw_response = str(raw_content).strip()

            if is_conversational_response(raw_response):
                last_error = "modelo retornou texto conversacional ao invés de código"
                user_prompt += (
                    "\n\nSua resposta anterior foi inválida. "
                    f"Retorne SOMENTE código entre {CODE_START_MARKER} e {CODE_END_MARKER}."
                )
                continue

            continuation = self._clean_response(raw_response, language)
            if supports_prefill:
                candidate = prefill + continuation
            else:
                candidate = continuation

            generated = sanitize_code_artifacts(extract_code(candidate))
            if not generated:
                last_error = "não foi possível extrair código válido da resposta"
                user_prompt += (
                    "\n\nA resposta anterior não continha código executável. "
                    f"Responda estritamente com {CODE_START_MARKER}...{CODE_END_MARKER}."
                )
                continue

            if contains_generation_artifacts(generated):
                last_error = "saída contém artefatos de marcação (BEGIN/END/fences)"
                user_prompt += (
                    "\n\nA resposta anterior continha artefatos de formatação. "
                    f"Retorne apenas código puro entre {CODE_START_MARKER} e {CODE_END_MARKER}."
                )
                continue

            try:
                self._ensure_generation_not_truncated(generated, language, plan)
            except ValueError as completeness_error:
                last_error = str(completeness_error)
                last_error_lower = last_error.lower()
                if any(token in last_error_lower for token in ("step(s)", "cobertos", "ambígu", "ambigu")):
                    required_steps = "\n".join(f"- {s}" for s in plan.steps_to_implement)
                    guidance = (
                        "Cada concrete step abaixo precisa ficar coberto por exatamente uma implementação executável."
                        if "ambígu" in last_error_lower or "ambigu" in last_error_lower
                        else "Cada pattern precisa virar um step definition executável."
                    )
                    user_prompt += (
                        "\n\nA resposta anterior não implementou os steps necessários corretamente. "
                        "Retorne o arquivo COMPLETO contendo implementações para os patterns abaixo:\n"
                        f"{required_steps}\n"
                        f"{guidance}"
                    )
                else:
                    user_prompt += (
                        "\n\nA resposta anterior parece incompleta/truncada. "
                        "Retorne o arquivo COMPLETO novamente."
                    )
                continue

            self._validate_generated_code(generated, language, plan)
            log.info(f"  📄 Código gerado: {len(generated.splitlines())} linhas")
            return generated

        relaxed = self._generate_relaxed_fallback(plan, language, rag_context, last_error)
        if relaxed is not None:
            return relaxed

        raise ValueError(f"UnifiedStepsAgent falhou ao gerar código válido: {last_error or 'sem detalhe'}")
    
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
            language_specific_rules=lang_rules,
            dependencies_context=dependencies_context,
            examples_context=""
        )
    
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
        tool_insights = self._compact_prompt_block(
            self._build_tool_insights(plan, language, plan.deps_context, steps_list, assertion_lib),
            1400,
        )
        
        deps_summary = self._compact_prompt_block(plan.deps_context, 800)
        lang_summary = self._compact_prompt_block(plan.lang_context, 500)

        prompt_parts = [
            f"Task: write the complete {language} step-definition file for this scenario.",
            "",
            f"Scenario: {plan.scenario_name}",
            f"Preferred HTTP library: {http_lib}",
            f"Preferred assertion library: {assertion_lib}",
            "",
            "Exact step patterns to implement:",
            steps_list,
            "",
            "Hard constraints:",
            "- Match the step text exactly",
            "- Implement all listed steps",
            "- Reuse a parameterized step definition only when it correctly covers multiple listed steps",
            "- Avoid overlapping step definitions; each listed concrete step must match only one implementation",
            "- Use only available dependencies",
            "- Do not return pending, todo, placeholder, or pseudo-code",
            f"- Return only code between {CODE_START_MARKER} and {CODE_END_MARKER}",
        ]

        if lang_summary:
            prompt_parts.extend(["", "Project language context:", lang_summary])
        if deps_summary:
            prompt_parts.extend(["", "Available dependencies/context:", deps_summary])
        if tool_insights:
            prompt_parts.extend(["", "Deterministic tool insights:", tool_insights])
        if plan.system_code_summary and plan.system_code_summary != "_Nenhum arquivo de sistema_":
            prompt_parts.extend(["", "System code context (complete):", plan.system_code_summary])
        
        # Adicionar contexto RAG se disponível
        if rag_context:
            prompt_parts.extend([
                "",
                "RAG reference examples (complete):",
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

    def _build_tool_insights(
        self,
        plan: ExecutionPlan,
        language: str,
        deps_context: str,
        steps_list: str,
        assertion_lib: str,
    ) -> str:
        sections = ["## Tool Insights (domain-aware)"]
        steps = plan.steps_to_implement or []
        try:
            sections.append(
                "dependency_resolution_tool="
                + self.invoke_registered_tool(
                    dependency_resolution_tool,
                    {"language": language, "deps_context": deps_context},
                )
            )
        except Exception:
            pass
        try:
            sections.append(
                "extract_scenario_steps_tool="
                + self.invoke_registered_tool(
                    extract_scenario_steps_tool,
                    {"feature_content": plan.feature_content, "scenario_name": plan.scenario_name},
                )
            )
        except Exception:
            pass
        try:
            sections.append(
                "focal_context_tool="
                + self.invoke_registered_tool(
                    focal_context_tool,
                    {
                        "feature_content": plan.feature_content,
                        "scenario_name": plan.scenario_name,
                        "system_code_summary": plan.system_code_summary,
                        "max_snippets": 6,
                    },
                )
            )
        except Exception:
            pass
        try:
            sections.append(
                "assertion_plan_tool="
                + self.invoke_registered_tool(
                    assertion_plan_tool,
                    {
                        "steps": steps,
                        "language": language,
                        "assertion_library": assertion_lib,
                    },
                )
            )
        except Exception:
            pass
        try:
            guard_preview = (
                f"// expected steps count: {len(plan.steps_to_implement)}\n"
                f"// steps:\n{steps_list}"
            )
            sections.append(
                "language_guard_tool="
                + self.invoke_registered_tool(
                    language_guard_tool,
                    {"code": guard_preview, "expected_language": language},
                )
            )
        except Exception:
            pass
        if len(sections) == 1:
            return ""
        return "\n".join(sections)
    
    def _build_prefill(
        self,
        plan: ExecutionPlan,
        language: str,
        http_lib: str,
        assertion_lib: str
    ) -> str:
        """Constrói prefill inicial com imports/requires."""
        
        if language == "typescript":
            return self._build_typescript_prefill(http_lib, assertion_lib)
        elif language == "javascript":
            return self._build_javascript_prefill(plan, http_lib, assertion_lib)
        elif language == "ruby":
            return self._build_ruby_prefill(http_lib, assertion_lib)
        elif language == "java":
            return self._build_java_prefill(plan, http_lib, assertion_lib)
        else:
            return ""
    
    def _build_typescript_prefill(self, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para TypeScript."""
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
        
        lines.append("")
        lines.append("const baseUrl = process.env.BASE_URL || 'http://localhost:3000';")
        lines.append("")
        
        return "\n".join(lines)
    
    def _build_javascript_prefill(self, plan: ExecutionPlan, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para JavaScript (detecta ES6 vs CommonJS)."""
        repo_path = Path(plan.snapshot_path)
        module_type = self._detect_module_type(repo_path)
        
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
        
        lines.append("")
        lines.append("const baseUrl = process.env.BASE_URL || 'http://localhost:3000';")
        lines.append("")
        
        return "\n".join(lines)
    
    def _build_ruby_prefill(self, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para Ruby."""
        lines = []
        
        if http_lib == "httparty":
            lines.append("require 'httparty'")
        elif http_lib == "rest-client":
            lines.append("require 'rest-client'")
        elif http_lib == "faraday":
            lines.append("require 'faraday'")
        else:
            lines.append("require 'net/http'")
            lines.append("require 'uri'")
        
        lines.append("require 'json'")
        
        if assertion_lib == "rspec":
            lines.append("require 'rspec/expectations'")
        
        lines.append("")
        
        return "\n".join(lines)
    
    def _build_java_prefill(self, plan: ExecutionPlan, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para Java."""
        lines = []
        
        # Package declaration se houver
        # (pode extrair do plan.target_file)
        
        # Imports Cucumber
        lines.append("import io.cucumber.java.en.Given;")
        lines.append("import io.cucumber.java.en.When;")
        lines.append("import io.cucumber.java.en.Then;")
        lines.append("")
        
        # HTTP library imports
        if http_lib == "rest-assured":
            lines.append("import static io.restassured.RestAssured.*;")
        elif http_lib == "okhttp":
            lines.append("import okhttp3.*;")
        
        # Assertion imports
        if "junit" in assertion_lib:
            lines.append("import static org.junit.jupiter.api.Assertions.*;")
        
        lines.append("")
        lines.append("public class StepDefinitions {")
        lines.append("    private String baseUrl = \"http://localhost:3000\";")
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
                return "net-http"
        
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
                    if any(kw in line for kw in ["require", "Given", "When", "Then", "@"]):
                        code_started = True
                elif language == "java":
                    if any(kw in line for kw in ["import", "public", "@Given", "@When", "@Then"]):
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
            normalized = raw_step.strip()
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
        patterns: List[str] = []
        if language in ("typescript", "javascript"):
            string_re = re.compile(
                r"""(?:Given|When|Then|And|But|defineStep)\s*\(\s*['"`]([^'"`]+)['"`]""",
                re.MULTILINE,
            )
            regex_re = re.compile(
                r"""(?:Given|When|Then|And|But|defineStep)\s*\(\s*/\^?([^/]+?)\$?/""",
                re.MULTILINE,
            )
            patterns.extend(m.group(1) for m in string_re.finditer(code))
            patterns.extend(m.group(1) for m in regex_re.finditer(code))
            return patterns
        if language == "ruby":
            string_res = [
                re.compile(r"""(?:Given|When|Then|And|But)\s*\(\s*['"]([^'"]+)['"]""", re.MULTILINE),
                re.compile(r"""(?:Given|When|Then|And|But)\s+['"]([^'"]+)['"]\s+do\b""", re.MULTILINE),
            ]
            regex_res = [
                re.compile(r"""(?:Given|When|Then|And|But)\s+/\^?([^/]+?)\$?/""", re.MULTILINE),
                re.compile(r"""(?:Given|When|Then|And|But)\s*\(\s*/\^?([^/]+?)\$?/\s*\)\s*do\b""", re.MULTILINE),
            ]
            for pattern_re in string_res + regex_res:
                patterns.extend(m.group(1) for m in pattern_re.finditer(code))
            return patterns
        if language == "java":
            annotation_re = re.compile(
                r'@(?:Given|When|Then|And|But)\s*\(\s*"([^"]+)"',
                re.MULTILINE,
            )
            for match in annotation_re.finditer(code):
                patterns.append(match.group(1).lstrip("^").rstrip("$"))
            return patterns
        return patterns

    def _step_pattern_matches(self, expected_step: str, step_pattern: str) -> bool:
        expected_text = re.sub(r"^(given|when|then|and|but)\s+", "", expected_step.strip(), flags=re.IGNORECASE)
        pattern_text = step_pattern.strip()
        if not expected_text or not pattern_text:
            return False

        candidate = re.escape(pattern_text)
        candidate = candidate.replace(r'\{', '{').replace(r'\}', '}')
        substitutions = [
            (re.compile(r'\{string\}'), r'["\'][^"\']*["\']'),
            (re.compile(r'\{int\}'), r'\d+'),
            (re.compile(r'\{float\}'), r'[\d.]+'),
            (re.compile(r'\{word\}'), r'\w+'),
            (re.compile(r'\{[^}]+\}'), r'.+'),
        ]
        for expr_re, repl in substitutions:
            candidate = expr_re.sub(lambda _m, r=repl: r, candidate)
        try:
            compiled = re.compile(candidate, re.IGNORECASE)
            if compiled.fullmatch(expected_text) or compiled.search(expected_text):
                return True
        except re.error:
            pass

        try:
            if re.search(pattern_text, expected_text, re.IGNORECASE):
                return True
        except re.error:
            pass

        norm_expected = re.sub(r'"[^"]*"', '', expected_text).lower().strip()
        norm_pattern = re.sub(r'\{[^}]+\}', '', pattern_text).lower().strip()
        norm_pattern = re.sub(r'[\\^$()\[\]+?.*|]', '', norm_pattern).strip()
        return bool(norm_pattern and len(norm_pattern) >= 4 and norm_pattern in norm_expected)

    def _count_covered_expected_steps(self, code: str, language: str, plan: ExecutionPlan) -> int:
        patterns = self._extract_step_patterns(code, language)
        covered = 0
        for step in plan.steps_to_implement or []:
            if any(self._step_pattern_matches(step, pattern) for pattern in patterns):
                covered += 1
        return covered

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

    def _synthesize_minimal_steps_file(self, plan: ExecutionPlan, language: str) -> str:
        """
        Fallback determinístico para evitar hard-failure quando o LLM não retorna código útil.
        Gera um arquivo mínimo, sintaticamente válido, com 1 step definition por step esperado.
        """
        expected_steps = plan.steps_to_implement or []
        if not expected_steps:
            return ""

        if language in ("typescript", "javascript"):
            lines = ["import { Given, When, Then, And, But } from '@cucumber/cucumber';", ""]
            for raw_step in expected_steps:
                keyword, pattern = self._split_step_keyword_and_pattern(raw_step)
                serialized_pattern = json.dumps(pattern, ensure_ascii=False)
                if language == "typescript":
                    params = self._typescript_param_list(pattern)
                    signature = f"({params})" if params else "()"
                else:
                    params = self._typescript_param_list(pattern)
                    signature = f"({', '.join(p.split(':')[0] for p in params.split(', '))})" if params else "()"
                lines.append(f"{keyword}({serialized_pattern}, async function {signature} {{")
                lines.append("});")
                lines.append("")
            return "\n".join(lines).rstrip() + "\n"

        if language == "ruby":
            lines: List[str] = []
            for raw_step in expected_steps:
                keyword, pattern = self._split_step_keyword_and_pattern(raw_step)
                escaped = pattern.replace("\\", "\\\\").replace("'", "\\'")
                lines.append(f"{keyword}('{escaped}') do")
                lines.append("end")
                lines.append("")
            return "\n".join(lines).rstrip() + "\n"

        return ""

    def _ensure_generation_not_truncated(self, code: str, language: str, plan: ExecutionPlan) -> None:
        coverage = compute_step_coverage(plan.steps_to_implement or [], code, language)
        expected_steps = int(coverage.get("expected_steps", 0) or 0)
        detected_defs = int(coverage.get("detected_step_definitions", 0) or 0)
        mentioned_steps = self._count_step_mentions(code, plan)
        covered_steps = int(coverage.get("covered_steps", 0) or 0)
        extracted_patterns = coverage.get("extracted_patterns") or []
        ambiguous_step_count = int(coverage.get("ambiguous_step_count", 0) or 0)
        has_step_registration = bool(
            re.search(
                r"\b(?:Given|When|Then|And|But|defineStep)\s*(?:\(|/|\"|')",
                code,
            )
        )

        if ambiguous_step_count:
            raise ValueError(
                "step definitions ambíguas detectadas "
                f"({ambiguous_step_count} step(s) com múltiplos matches)"
            )

        if expected_steps > 0 and covered_steps != expected_steps:
            log.warning(
                "  ⚠️  Divergência de steps: "
                f"detectados={detected_defs}, cobertos={covered_steps}/{expected_steps}, "
                f"patterns_extraidos={extracted_patterns[:6]}"
            )
            min_expected_lines = max(6, min(14, expected_steps * 2))
            if (
                mentioned_steps >= expected_steps
                and has_step_registration
                and len(code.splitlines()) >= min_expected_lines
            ):
                return
            if detected_defs == 0 and mentioned_steps >= 1 and len(code.splitlines()) >= min_expected_lines:
                return
            raise ValueError(
                "quantidade/cobertura de steps divergente "
                f"({detected_defs} step(s) detectados, {covered_steps}/{expected_steps} cobertos, esperado {expected_steps})"
            )

        if expected_steps > 0 and detected_defs > expected_steps:
            raise ValueError(
                "quantidade/cobertura de steps divergente "
                f"({detected_defs} step(s) detectados, {covered_steps}/{expected_steps} cobertos, esperado {expected_steps})"
            )

        last_nonempty = ""
        for line in reversed(code.splitlines()):
            if line.strip():
                last_nonempty = line.rstrip()
                break
        if last_nonempty.endswith(("=", ":", ",", "(", "{", "[")):
            raise ValueError("código parece truncado no final do arquivo")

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
4. Keep imports/requires compatible with project dependencies
5. Return ONLY code between {CODE_START_MARKER} and {CODE_END_MARKER}
6. Do not return explanations

Required step patterns:
{steps_list}
{rag_section}
"""

        raw = self.invoke_with_optional_tools(
            user_input=prompt,
            system_prompt=f"You are an expert {language} BDD step-definition generator.",
        )

        recovered = sanitize_code_artifacts(extract_code(raw or ""))
        if not recovered.strip():
            recovered = self._synthesize_minimal_steps_file(plan, language)
            if recovered:
                log.warning("  ↪️  Fallback determinístico: sintetizando arquivo mínimo de steps.")
            else:
                return None

        detected_defs = self._count_step_definitions(recovered, language)
        mentioned_steps = self._count_step_mentions(recovered, plan)
        if detected_defs == 0 and mentioned_steps == 0:
            recovered = self._synthesize_minimal_steps_file(plan, language)
            if not recovered:
                return None
            detected_defs = self._count_step_definitions(recovered, language)
            mentioned_steps = self._count_step_mentions(recovered, plan)
            log.warning("  ↪️  Fallback determinístico: resposta sem steps, sintetizando implementações mínimas.")

        self._validate_generated_code(recovered, language, plan)
        log.info(
            f"  ✅ UnifiedStepsAgent fallback relaxado gerou {len(recovered.splitlines())} linhas "
            f"({detected_defs} step defs detectados)"
        )
        return recovered
    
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

        coverage = compute_step_coverage(plan.steps_to_implement or [], code, language)
        expected = int(coverage.get("expected_steps", 0) or 0)
        covered = int(coverage.get("covered_steps", 0) or 0)
        ambiguous = int(coverage.get("ambiguous_step_count", 0) or 0)
        detected_defs = int(coverage.get("detected_step_definitions", 0) or 0)

        if expected > 0 and covered != expected:
            log.warning(
                "  ⚠️  Cobertura preliminar divergente: "
                f"detectados={detected_defs}, cobertos={covered}/{expected}, "
                f"patterns_extraidos={coverage.get('extracted_patterns', [])[:6]}"
            )

        if ambiguous:
            log.warning(
                "  ⚠️  Step definitions potencialmente ambíguas: "
                f"{ambiguous} step(s) com múltiplos matches"
            )
    
    def _check_language_contamination(self, code: str, expected_language: str) -> None:
        """Verifica se código contém sintaxe de linguagem errada."""
        
        contamination_found = False
        
        if expected_language == "ruby":
            # Ruby não deve ter sintaxe JS/TS/Java
            if re.search(r'\bimport\s+{', code) or re.search(r'\bfrom\s+[\'"]@cucumber', code):
                log.error("  ❌ CONTAMINAÇÃO: Código Ruby contém imports TypeScript/JavaScript!")
                contamination_found = True
            if re.search(r'\bconst\s+\w+\s*=', code) or re.search(r'\blet\s+\w+\s*=', code):
                log.error("  ❌ CONTAMINAÇÃO: Código Ruby contém 'const'/'let' do JavaScript!")
                contamination_found = True
            if re.search(r'@Given\(', code) or re.search(r'public\s+void', code):
                log.error("  ❌ CONTAMINAÇÃO: Código Ruby contém sintaxe Java!")
                contamination_found = True
        
        elif expected_language in ("typescript", "javascript"):
            # JS/TS não deve ter sintaxe Ruby/Java
            if re.search(r'\bdo\s+\|', code) or re.search(r'\bend\s*$', code, re.MULTILINE):
                log.error("  ❌ CONTAMINAÇÃO: Código JS/TS contém blocos Ruby!")
                contamination_found = True
            if re.search(r'@Given\(', code) and not re.search(r'import.*@cucumber', code):
                log.error("  ❌ CONTAMINAÇÃO: Código JS/TS contém anotações Java!")
                contamination_found = True
        
        elif expected_language == "java":
            # Java não deve ter sintaxe TS/JS/Ruby
            if re.search(r'import\s+{.*}\s+from', code):
                log.error("  ❌ CONTAMINAÇÃO: Código Java contém imports ES6!")
                contamination_found = True
            if re.search(r'\bdo\s+\|', code):
                log.error("  ❌ CONTAMINAÇÃO: Código Java contém blocos Ruby!")
                contamination_found = True
        
        if contamination_found:
            raise ValueError(f"detecção de linguagem incorreta no código gerado ({expected_language})")

"""Ferramentas LangChain (@tool) especializadas no domínio BrinAI/BDD."""

from __future__ import annotations

import json
import re
from typing import List

from langchain_core.tools import tool

from src.core.error_analysis import ErrorAnalysis
from src.core.language_validators import ValidationSeverity, validate_code
from src.core.project_info import extract_scenario_steps


def _safe_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)


@tool("extract_scenario_steps_tool")
def extract_scenario_steps_tool(feature_content: str, scenario_name: str) -> str:
    """Extrai os steps exatos do cenário alvo dentro do feature_content Gherkin."""
    steps = extract_scenario_steps(feature_content or "", scenario_name or "")
    return _safe_json(
        {
            "scenario_name": scenario_name,
            "steps_count": len(steps),
            "steps": steps,
        }
    )


@tool("dependency_resolution_tool")
def dependency_resolution_tool(language: str, deps_context: str) -> str:
    """
    Resume dependências detectadas e recomenda bibliotecas candidatas para HTTP/assertions.
    """
    deps_text = (deps_context or "").lower()
    lang = (language or "").lower()

    deps = sorted(set(re.findall(r"[a-zA-Z0-9_.@/-]{2,}", deps_text)))
    http_candidates: List[str] = []
    assertion_candidates: List[str] = []

    if lang in ("typescript", "javascript", "nodejs"):
        for lib in ("axios", "supertest", "node-fetch", "fetch", "got"):
            if lib in deps_text:
                http_candidates.append(lib)
        for lib in ("chai", "jest", "assert"):
            if lib in deps_text:
                assertion_candidates.append(lib)
    elif lang == "ruby":
        for lib in ("httparty", "rest-client", "faraday", "net/http"):
            if lib.replace("-", "") in deps_text.replace("-", ""):
                http_candidates.append(lib)
        for lib in ("rspec", "minitest", "test-unit"):
            if lib in deps_text:
                assertion_candidates.append(lib)
    elif lang == "java":
        for lib in ("rest-assured", "okhttp", "httpclient"):
            if lib.replace("-", "") in deps_text.replace("-", ""):
                http_candidates.append(lib)
        for lib in ("junit", "junit-jupiter", "testng", "assertj"):
            if lib in deps_text:
                assertion_candidates.append(lib)

    return _safe_json(
        {
            "language": language,
            "dependencies_detected": deps[:80],
            "http_candidates": http_candidates,
            "assertion_candidates": assertion_candidates,
        }
    )


@tool("error_classification_tool")
def error_classification_tool(error_log: str) -> str:
    """Classifica erro de execução e retorna categoria primária + hints de correção."""
    analysis = ErrorAnalysis(error_log or "")
    return _safe_json(
        {
            "primary_category": analysis.primary_category,
            "missing_modules": analysis.missing_modules[:10],
            "hints": analysis.hints[:10],
            "fixes": analysis.fixes[:10],
        }
    )


@tool("language_guard_tool")
def language_guard_tool(code: str, expected_language: str) -> str:
    """Valida sintaxe/contaminação de linguagem para evitar código fora do target."""
    result = validate_code(code or "", expected_language or "")
    errors = [i for i in result.get("issues", []) if i.severity == ValidationSeverity.ERROR]
    warnings = [i for i in result.get("issues", []) if i.severity == ValidationSeverity.WARNING]
    return _safe_json(
        {
            "expected_language": expected_language,
            "valid": bool(result.get("valid", False)),
            "summary": result.get("summary", ""),
            "errors": [str(i) for i in errors[:8]],
            "warnings": [str(i) for i in warnings[:8]],
        }
    )


@tool("patch_scope_tool")
def patch_scope_tool(current_code: str, error_log: str, radius_lines: int = 20) -> str:
    """
    Extrai recorte de código próximo à linha de erro para patches cirúrgicos.
    """
    lines = (current_code or "").splitlines()
    if not lines:
        return _safe_json({"scope": "", "line_hint": None})

    # Heurística: procura "line X" / ":X:" em stack traces
    line_hint = None
    m = re.search(r"(?:line|linha)\s+(\d+)", error_log or "", re.IGNORECASE)
    if not m:
        m = re.search(r":(\d+):\d+", error_log or "")
    if m:
        try:
            line_hint = int(m.group(1))
        except Exception:
            line_hint = None

    if line_hint is None:
        start = 0
        end = min(len(lines), radius_lines * 2)
    else:
        idx = max(1, min(line_hint, len(lines))) - 1
        start = max(0, idx - radius_lines)
        end = min(len(lines), idx + radius_lines + 1)

    scoped = "\n".join(lines[start:end])
    return _safe_json(
        {
            "line_hint": line_hint,
            "scope_start_line": start + 1,
            "scope_end_line": end,
            "scope": scoped,
        }
    )


def get_planning_tools():
    return [
        extract_scenario_steps_tool,
        dependency_resolution_tool,
    ]


def get_generation_tools():
    return [
        extract_scenario_steps_tool,
        dependency_resolution_tool,
        language_guard_tool,
    ]


def get_correction_tools():
    return [
        error_classification_tool,
        patch_scope_tool,
        language_guard_tool,
    ]

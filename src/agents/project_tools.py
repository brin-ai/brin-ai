"""Ferramentas LangChain (@tool) e heurísticas de seleção para BrinAI/BDD."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict, List, Tuple

from langchain_core.tools import tool

from src.core.codebase_context import CodebaseContextBuilder
from src.core.error_analysis import ErrorAnalysis
from src.core.language_validators import ValidationSeverity, validate_code
from src.core.project_info import extract_scenario_steps
from src.core.step_coverage import compute_step_coverage


_SCENARIO_STOPWORDS = {
    "given",
    "when",
    "then",
    "and",
    "but",
    "the",
    "a",
    "an",
    "to",
    "of",
    "for",
    "with",
    "without",
    "from",
    "into",
    "onto",
    "this",
    "that",
    "these",
    "those",
    "should",
    "must",
    "will",
    "can",
    "could",
    "would",
    "user",
    "users",
    "response",
    "request",
}

_CODEBASE_CONTEXT_BUILDER = CodebaseContextBuilder()


def _safe_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)


def _normalize_language(language: str) -> str:
    lang = (language or "").lower()
    if lang == "nodejs":
        return "typescript"
    return lang


def _has_useful_system_context(system_code_summary: str) -> bool:
    summary = (system_code_summary or "").strip()
    return bool(summary and summary != "_Nenhum arquivo de sistema_" and len(summary) >= 40)


def _has_assertion_like_steps(steps: List[str]) -> bool:
    for step in steps or []:
        lowered = (step or "").lower()
        if lowered.startswith("then ") or lowered.startswith("and "):
            return True
        if any(
            token in lowered
            for token in ("should", "contains", "contain", "response", "status", "equal", "match")
        ):
            return True
    return False


def _looks_like_cross_language_code(code: str, expected_language: str) -> bool:
    snippet = (code or "")[:1200]
    lowered = snippet.lower()
    lang = _normalize_language(expected_language)
    if not lowered.strip():
        return False

    cross_language_markers = {
        "typescript": ("require '", "def ", "public class ", "@given(", "@when(", "@then("),
        "javascript": ("require '", "def ", "public class ", "@given(", "@when(", "@then("),
        "ruby": ("import ", "public class ", "@given(", "@when(", "@then(", "function (", "=>"),
        "java": ("require '", "def ", "given('", "when('", "then('", "async function"),
    }
    return any(marker in lowered for marker in cross_language_markers.get(lang, ()))


def _dedupe_tool_names(tool_names: List[str]) -> List[str]:
    ordered: List[str] = []
    seen = set()
    for tool_name in tool_names:
        if tool_name in seen:
            continue
        seen.add(tool_name)
        ordered.append(tool_name)
    return ordered


def select_planning_tool_names(
    *,
    steps: List[str],
    system_code_summary: str,
) -> List[str]:
    selected = [
        "extract_scenario_steps_tool",
        "dependency_resolution_tool",
    ]
    if steps:
        selected.append("project_step_examples_tool")
    if _has_useful_system_context(system_code_summary):
        selected.append("focal_context_tool")
    if _has_assertion_like_steps(steps):
        selected.append("assertion_plan_tool")
    return _dedupe_tool_names(selected)


def select_generation_tool_names(
    *,
    steps: List[str],
    system_code_summary: str,
    language: str,
    preview_code: str = "",
) -> List[str]:
    selected = select_planning_tool_names(
        steps=steps,
        system_code_summary=system_code_summary,
    )
    if preview_code and _looks_like_cross_language_code(preview_code, language):
        selected.append("language_guard_tool")
    return _dedupe_tool_names(selected)


def select_correction_tool_names(
    *,
    expected_steps: List[str],
    current_code: str,
    error_log: str,
    system_code_summary: str,
    language: str,
) -> List[str]:
    selected = [
        "error_classification_tool",
        "patch_scope_tool",
    ]
    if expected_steps and (current_code or "").strip():
        selected.append("step_coverage_tool")
    if expected_steps:
        selected.append("project_step_examples_tool")
    if _has_useful_system_context(system_code_summary):
        selected.append("focal_context_tool")
    if _has_assertion_like_steps(expected_steps):
        selected.append("assertion_plan_tool")

    lowered_error = (error_log or "").lower()
    if (
        _looks_like_cross_language_code(current_code, language)
        or any(
            token in lowered_error
            for token in ("syntaxerror", "syntax error", "unexpected token", "parseerror", "parsererror")
        )
    ):
        selected.append("language_guard_tool")
    return _dedupe_tool_names(selected)


def _extract_relevant_terms(scenario_name: str, steps: List[str]) -> List[str]:
    raw_terms: List[str] = []
    source_texts = [scenario_name or "", *(steps or [])]

    for text in source_texts:
        if not text:
            continue
        raw_terms.extend(re.findall(r"/[A-Za-z0-9_./{}-]+", text))
        raw_terms.extend(re.findall(r'"([^"]+)"', text))
        raw_terms.extend(re.findall(r"'([^']+)'", text))
        raw_terms.extend(re.findall(r"[A-Za-z][A-Za-z0-9_:-]{2,}", text))

    normalized: List[str] = []
    seen = set()
    for term in raw_terms:
        cleaned = term.strip().strip(".,:;()[]{}")
        lowered = cleaned.lower()
        if not cleaned or lowered in _SCENARIO_STOPWORDS:
            continue
        if lowered.startswith("{") and lowered.endswith("}"):
            continue
        if len(lowered) < 3 and not lowered.startswith("/"):
            continue
        if lowered in seen:
            continue
        seen.add(lowered)
        normalized.append(cleaned)
    return normalized[:24]


def _score_system_line(line: str, terms: List[str]) -> int:
    lowered = line.lower()
    score = 0
    for term in terms:
        term_lower = term.lower()
        if term_lower and term_lower in lowered:
            score += 3 if len(term_lower) >= 6 else 2
    if re.search(r"\b(class|interface|type|enum|def|function|async function)\b", line):
        score += 1
    if re.search(r"\b(get|post|put|patch|delete)\b|/[A-Za-z0-9_./{}-]+", lowered):
        score += 1
    return score


def _safe_read_text(path: Path, *, max_chars: int = 80_000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")[:max_chars]
    except Exception:
        return ""


def _iter_context_files(repo_path: Path, target_file: Path | None = None) -> List[Path]:
    skip_dirs = {
        ".git",
        "node_modules",
        "dist",
        "build",
        "coverage",
        ".pytest_cache",
        "__pycache__",
        "__mocks__",
    }
    allowed_suffixes = {".ts", ".tsx", ".js", ".jsx", ".rb", ".java", ".py"}
    files: List[Path] = []
    if not repo_path.exists():
        return files

    resolved_target = None
    try:
        resolved_target = target_file.resolve() if target_file else None
    except Exception:
        resolved_target = target_file

    for path in repo_path.rglob("*"):
        if not path.is_file() or path.suffix not in allowed_suffixes:
            continue
        if any(part.endswith(".test") for part in path.with_suffix("").parts):
            continue
        if re.search(r"\.(test|spec)\.[A-Za-z0-9]+$", path.name):
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if "tests" in path.parts:
            continue
        try:
            if resolved_target and path.resolve() == resolved_target:
                continue
        except Exception:
            if target_file and str(path) == str(target_file):
                continue
        files.append(path)
        if len(files) >= 400:
            break
    return files


def _term_variants(terms: List[str]) -> List[str]:
    variants: List[str] = []
    seen = set()
    for term in terms or []:
        for piece in re.findall(r"[A-Za-z][A-Za-z0-9_:-]{2,}|/[A-Za-z0-9_./{}-]+", term):
            cleaned = piece.strip("/").lower()
            candidates = {cleaned, cleaned.rstrip("s"), f"{cleaned}s"}
            if cleaned.startswith("auth"):
                candidates.add("auth")
                candidates.add("authentication")
            for candidate in candidates:
                if len(candidate) < 3 or candidate in seen:
                    continue
                seen.add(candidate)
                variants.append(candidate)
    return variants[:40]


def _extract_repo_focal_lines(
    repo_path: str,
    target_file: str,
    terms: List[str],
    *,
    max_snippets: int,
) -> List[str]:
    root = Path(repo_path) if repo_path else None
    if not root:
        return []

    target = Path(target_file) if target_file else None
    variants = _term_variants(terms)
    ranked: List[Tuple[int, str]] = []

    important_line_re = re.compile(
        r"collectionName\s*\(|collection\s*\(|apiPrefixes|router\."
        r"|getHTTPServer|httpServer|Authorization|Bearer|EnsureAuthentication",
        re.IGNORECASE,
    )

    for path in _iter_context_files(root, target):
        rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        rel_lower = rel.lower()
        path_score = sum(2 for term in variants if term and term in rel_lower)
        if path_score == 0 and not re.search(r"(repository|routes?|middleware|server|apiapp|factory)", rel_lower):
            continue

        lines = _safe_read_text(path).splitlines()
        for idx, raw_line in enumerate(lines, 1):
            line = raw_line.strip()
            if not line:
                continue
            score = path_score + _score_system_line(line, terms)
            if re.search(r"collectionName\s*\(|collection\s*\(", line, re.IGNORECASE):
                score += 12
            elif re.search(r"Authorization|Bearer|EnsureAuthentication", line, re.IGNORECASE):
                score += 14
            elif re.search(r"getHTTPServer|httpServer", line, re.IGNORECASE):
                score += 8
            elif re.search(r"router\.", line, re.IGNORECASE):
                score += 14
            elif re.search(r"apiPrefixes", line, re.IGNORECASE):
                score += 8
            elif important_line_re.search(line):
                score += 3
            if re.search(r"(repository|infrastructure/persistence|routes?|middleware|server)", rel_lower):
                score += 2
            if any(term in line.lower() for term in variants):
                score += 2
            if score <= 2:
                continue

            ranked.append((score, f"{rel}:{idx}: {line}"))

            if re.search(r"\bcollectionName\s*\(\s*\)\s*:", line) and idx < len(lines):
                next_line = lines[idx].strip()
                if next_line:
                    ranked.append((score + 1, f"{rel}:{idx + 1}: {next_line}"))
            if re.search(r"\brouter\.", line) and idx < len(lines):
                for offset in range(1, min(4, len(lines) - idx + 1)):
                    neighbor = lines[idx - 1 + offset].strip()
                    if neighbor:
                        ranked.append((max(1, score - 1), f"{rel}:{idx + offset}: {neighbor}"))
            if "getHTTPServer" in line and idx > 1:
                prev_line = lines[idx - 2].strip()
                if prev_line:
                    ranked.append((score, f"{rel}:{idx - 1}: {prev_line}"))

    ranked.sort(key=lambda item: (-item[0], len(item[1]), item[1]))

    def category_for(line: str) -> str:
        path_part, _, content_part = line.partition(": ")
        lowered_path = path_part.lower()
        lowered_content = (content_part or line).lower()
        if "collectionname" in lowered_content or "collection(" in lowered_content:
            return "storage"
        if (
            "authorization" in lowered_content
            or "bearer" in lowered_content
            or "ensureauthentication" in lowered_path
            or lowered_content.strip() in {"auth,", "auth)", "auth"}
            or lowered_content.strip().startswith("auth,")
        ):
            return "auth"
        if (
            "router." in lowered_content
            or "apiprefixes" in lowered_content
            or "/api/" in lowered_content
            or "/routes/" in f"/{lowered_path}/"
        ):
            return "route"
        if (
            "gethttpserver" in lowered_content
            or "httpserver" in lowered_content
            or lowered_path.endswith("server.ts")
            or lowered_path.endswith("apiapp.ts")
        ):
            return "server"
        return "other"

    category_limits = {
        "route": 3,
        "auth": 2,
        "storage": 4,
        "server": 2,
        "other": 2,
    }
    category_counts: Dict[str, int] = {}
    selected: List[str] = []
    seen = set()
    for preferred_category in ("route", "auth", "storage", "server", "other"):
        for _score, line in ranked:
            if category_for(line) != preferred_category or line in seen:
                continue
            seen.add(line)
            selected.append(line)
            category_counts[preferred_category] = category_counts.get(preferred_category, 0) + 1
            break
        if len(selected) >= max(1, max_snippets):
            return selected

    for _score, line in ranked:
        if line in seen:
            continue
        category = category_for(line)
        if category_counts.get(category, 0) >= category_limits.get(category, 2):
            continue
        seen.add(line)
        selected.append(line)
        category_counts[category] = category_counts.get(category, 0) + 1
        if len(selected) >= max(1, max_snippets):
            break
    return selected


def _extract_identifiers(lines: List[str]) -> List[str]:
    identifiers: List[str] = []
    seen = set()
    for line in lines:
        matches = re.findall(
            r"\b[A-Z][A-Za-z0-9_]+\b|\b[a-z_][A-Za-z0-9_]*(?=\s*\()",
            line,
        )
        for match in matches:
            if match not in seen:
                seen.add(match)
                identifiers.append(match)
    return identifiers[:12]


def _split_steps_by_phase(steps: List[str]) -> Tuple[List[str], List[str], List[str]]:
    setup_steps: List[str] = []
    action_steps: List[str] = []
    assertion_steps: List[str] = []

    phase = "setup"
    for step in steps or []:
        keyword_match = re.match(r"^\s*(Given|When|Then|And|But)\b", step or "", re.IGNORECASE)
        keyword = keyword_match.group(1).lower() if keyword_match else ""

        if keyword == "when":
            phase = "action"
        elif keyword == "then":
            phase = "assertion"

        if phase == "setup":
            setup_steps.append(step)
        elif phase == "action":
            if keyword == "then":
                assertion_steps.append(step)
                phase = "assertion"
            else:
                action_steps.append(step)
        else:
            assertion_steps.append(step)

    return setup_steps, action_steps, assertion_steps


def _recommended_assertion_patterns(language: str, assertion_library: str) -> Dict[str, str]:
    lang = _normalize_language(language)
    lib = (assertion_library or "").lower()

    if lang in ("typescript", "javascript"):
        if lib == "chai":
            return {
                "equality": "expect(actual).to.equal(expected);",
                "deep_equality": "expect(actual).to.deep.equal(expected);",
                "contains": "expect(actual).to.contain(expected);",
                "length": "expect(items).to.have.lengthOf(expected);",
                "status_code": "expect(response.status).to.equal(statusCode);",
            }
        if lib == "jest":
            return {
                "equality": "expect(actual).toBe(expected);",
                "deep_equality": "expect(actual).toEqual(expected);",
                "contains": "expect(actual).toContain(expected);",
                "length": "expect(items).toHaveLength(expected);",
                "status_code": "expect(response.status).toBe(statusCode);",
            }
        return {
            "equality": "assert.strictEqual(actual, expected);",
            "deep_equality": "assert.deepStrictEqual(actual, expected);",
            "contains": "assert.ok(actual.includes(expected));",
            "length": "assert.strictEqual(items.length, expected);",
            "status_code": "assert.strictEqual(response.status, statusCode);",
        }

    if lang == "ruby":
        if lib == "rspec":
            return {
                "equality": "expect(actual).to eq(expected)",
                "deep_equality": "expect(actual).to eq(expected)",
                "contains": "expect(actual).to include(expected)",
                "length": "expect(items.length).to eq(expected)",
                "status_code": "expect(response.code.to_i).to eq(status_code)",
            }
        return {
            "equality": "assert_equal expected, actual",
            "contains": "assert_includes actual, expected",
            "length": "assert_equal expected, items.length",
            "status_code": "assert_equal status_code, response.code.to_i",
        }

    if lang == "java":
        return {
            "equality": "assertEquals(expected, actual);",
            "contains": "assertTrue(actual.contains(expected));",
            "length": "assertEquals(expected, items.size());",
            "status_code": "assertEquals(statusCode, response.getStatusCode());",
        }

    return {}


def _infer_oracle_kind(step: str) -> str:
    lowered = (step or "").lower()
    if "status code" in lowered or re.search(r"\bstatus\b", lowered):
        return "status_code"
    if "empty" in lowered:
        return "empty"
    if "error" in lowered or "exception" in lowered or "fail" in lowered:
        return "error"
    if "contain" in lowered or "include" in lowered:
        return "contains"
    if "count" in lowered or "size" in lowered or "length" in lowered or "list" in lowered:
        return "collection_size"
    if "redirect" in lowered or "page" in lowered or "url" in lowered or "location" in lowered:
        return "location"
    if "equal" in lowered or "match" in lowered or "be " in lowered:
        return "equality"
    return "observation"


@tool("extract_scenario_steps_tool")
def extract_scenario_steps_tool(feature_content: str, scenario_name: str) -> str:
    """Extract the exact Given/When/Then step patterns for a specific scenario from a Gherkin feature file.
    Call this when you need the canonical list of steps that must be implemented or verified.
    Returns JSON with keys: steps (list[str]), scenario_name (str), step_count (int)."""
    steps = extract_scenario_steps(feature_content or "", scenario_name or "")
    return _safe_json(
        {
            "scenario_name": scenario_name,
            "steps_count": len(steps),
            "steps": steps,
        }
    )


@tool("focal_context_tool")
def focal_context_tool(
    feature_content: str,
    scenario_name: str,
    system_code_summary: str,
    max_snippets: int = 6,
    repo_path: str = "",
    target_file: str = "",
) -> str:
    """Retrieve the most relevant system code snippets, routes, and identifiers for a scenario.
    Call this when you need to know what existing API endpoints, helpers, or constants are available
    for the scenario being implemented. Reduces noise by filtering to scenario-relevant lines.
    Returns JSON with keys: matched_lines, repo_context_lines, matched_routes, matched_identifiers, concise_context."""
    steps = extract_scenario_steps(feature_content or "", scenario_name or "")
    terms = _extract_relevant_terms(scenario_name or "", steps)

    ranked_lines: List[Tuple[int, str]] = []
    for raw_line in (system_code_summary or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("##", "```")):
            continue
        score = _score_system_line(line, terms)
        if score > 0:
            ranked_lines.append((score, raw_line))

    ranked_lines.sort(key=lambda item: (-item[0], len(item[1])))

    matched_lines: List[str] = []
    seen = set()
    for _score, line in ranked_lines:
        if line in seen:
            continue
        seen.add(line)
        matched_lines.append(line)
        if len(matched_lines) >= max_snippets:
            break

    matched_routes = [
        line for line in matched_lines
        if re.search(r"\b(get|post|put|patch|delete)\b|/[A-Za-z0-9_./{}-]+", line.lower())
    ][: max(1, min(3, max_snippets))]

    repo_context_lines = _extract_repo_focal_lines(
        repo_path,
        target_file,
        terms,
        max_snippets=max_snippets,
    ) if repo_path else []
    combined_lines = [*matched_lines, *repo_context_lines]

    data = {
        "scenario_name": scenario_name,
        "steps_count": len(steps),
        "scenario_terms": terms,
        "matched_lines": matched_lines,
        "repo_context_lines": repo_context_lines,
        "matched_routes": matched_routes,
        "matched_identifiers": _extract_identifiers(combined_lines),
        "concise_context": "\n".join(combined_lines),
    }
    return _safe_json(data)


@tool("project_step_examples_tool")
def project_step_examples_tool(
    repo_path: str,
    target_file: str,
    language: str,
    feature_content: str,
    scenario_name: str,
    max_examples: int = 4,
) -> str:
    """Find existing step definition files in the project and extract reusable patterns.
    Call this to learn the project's import conventions, decorator syntax, helper usage, and
    coding style before generating new step definitions — avoids inventing non-existent helpers.
    Returns JSON with keys: style_hints, common_signature_lines, examples, support_hints, support_examples."""
    if not repo_path or not target_file:
        return _safe_json(
            {
                "language": _normalize_language(language),
                "scenario_name": scenario_name,
                "scenario_terms": [],
                "example_count": 0,
                "style_hints": [],
                "common_signature_lines": [],
                "examples": [],
                "support_example_count": 0,
                "support_hints": [],
                "support_examples": [],
            }
        )

    try:
        inspection = _CODEBASE_CONTEXT_BUILDER.inspect_step_definitions(
            repo_path=Path(repo_path),
            language=_normalize_language(language),
            target_file=Path(target_file),
            scenario_name=scenario_name or "",
            feature_content=feature_content or "",
            max_files=max(1, min(int(max_examples or 4), 5)),
        )
    except Exception:
        inspection = {
            "scenario_terms": [],
            "example_count": 0,
            "style_hints": [],
            "common_signature_lines": [],
            "examples": [],
            "support_example_count": 0,
            "support_hints": [],
            "support_examples": [],
        }

    data = {
        "language": _normalize_language(language),
        "scenario_name": scenario_name,
        "scenario_terms": inspection.get("scenario_terms", []),
        "example_count": inspection.get("example_count", 0),
        "style_hints": inspection.get("style_hints", [])[:6],
        "common_signature_lines": inspection.get("common_signature_lines", [])[:4],
        "examples": inspection.get("examples", [])[: max(1, min(int(max_examples or 4), 5))],
        "support_example_count": inspection.get("support_example_count", 0),
        "support_hints": inspection.get("support_hints", [])[:6],
        "support_examples": inspection.get("support_examples", [])[: max(1, min(int(max_examples or 4), 3))],
    }
    return _safe_json(data)


@tool("dependency_resolution_tool")
def dependency_resolution_tool(language: str, deps_context: str) -> str:
    """List detected project dependencies and recommend which HTTP client and assertion libraries to use.
    Call this when you are unsure which packages are available for HTTP requests (axios, fetch, supertest,
    RestAssured, etc.) or for assertions (chai, jest, RSpec, JUnit). Avoids importing missing packages.
    Returns JSON with keys: http_candidates, assertion_candidates, available_packages, recommendations."""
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


@tool("assertion_plan_tool")
def assertion_plan_tool(steps: List[str], language: str, assertion_library: str = "") -> str:
    """Infer likely assertion oracles and verification patterns from BDD Then/And steps.
    Call this to understand what should be checked in Then steps — status codes, response body fields,
    database state — and which assertion syntax matches the project's library.
    Returns JSON with keys: assertion_hints, oracle_checks, suggested_assertions, setup_actions."""
    setup_steps, action_steps, assertion_steps = _split_steps_by_phase(steps or [])
    recommendation_map = _recommended_assertion_patterns(language, assertion_library)

    inferred_oracles = []
    for step in assertion_steps:
        kind = _infer_oracle_kind(step)
        inferred_oracles.append(
            {
                "step": step,
                "kind": kind,
                "recommended_pattern": recommendation_map.get(kind) or recommendation_map.get("equality", ""),
            }
        )

    setup_hints: List[str] = []
    action_hints: List[str] = []
    joined_setup = " ".join(setup_steps).lower()
    joined_actions = " ".join(action_steps).lower()

    if "authenticated" in joined_setup or "signed in" in joined_setup or "token" in joined_setup:
        setup_hints.append("Prepare authentication or user/session state before the action step.")
    if "with body" in joined_setup or "with body" in joined_actions or "docstring" in joined_actions:
        setup_hints.append("Preserve request payload/docstring parsing and reuse it in the action step.")
    if re.search(r"\b(post|get|put|patch|delete)\b", joined_setup + " " + joined_actions):
        action_hints.append("Keep the HTTP verb and endpoint aligned with the scenario text.")
    if "{string}" in " ".join(steps or []):
        action_hints.append("Map quoted/string placeholders to function parameters instead of hardcoding literals.")

    data = {
        "language": _normalize_language(language),
        "assertion_library": assertion_library,
        "setup_steps": setup_steps,
        "action_steps": action_steps,
        "assertion_steps": assertion_steps,
        "setup_hints": setup_hints,
        "action_hints": action_hints,
        "inferred_oracles": inferred_oracles,
        "recommended_patterns": recommendation_map,
        "oracle_guardrail": "Prefer assertions derived from the Then steps and expected behaviour, not from observed implementation output.",
    }
    return _safe_json(data)


@tool("error_classification_tool")
def error_classification_tool(error_log: str) -> str:
    """Classify a Cucumber test execution error and get targeted correction hints.
    Call this first when analyzing a failing test to identify the error category
    (import_error, syntax_error, step_match, runtime, assertion) and avoid guessing the fix.
    Returns JSON with keys: category, severity, primary_hint, secondary_hints, error_line."""
    analysis = ErrorAnalysis(error_log or "")
    return _safe_json(
        {
            "primary_category": analysis.primary_category,
            "missing_modules": analysis.missing_modules[:10],
            "hints": analysis.hints[:10],
            "fixes": analysis.fixes[:10],
        }
    )


@tool("step_coverage_tool")
def step_coverage_tool(expected_steps: List[str], code: str, language: str) -> str:
    """Check whether generated code implements all required BDD step patterns.
    Call this to identify missing, duplicate, or ambiguous step definitions before finalizing output.
    Prevents submitting code that silently skips required steps.
    Returns JSON with keys: covered_steps, missing_steps, duplicate_steps, coverage_pct."""
    normalized_language = _normalize_language(language)
    coverage = compute_step_coverage(expected_steps or [], code or "", normalized_language)

    data = {
        "language": normalized_language,
        "expected_steps": coverage["expected_steps"],
        "covered_steps": coverage["covered_steps"],
        "detected_step_definitions": coverage["detected_step_definitions"],
        "coverage_ratio": coverage["coverage_ratio"],
        "missing_steps": coverage["missing_steps"],
        "covering_pattern_count": coverage["covering_pattern_count"],
        "ambiguous_step_count": coverage["ambiguous_step_count"],
        "ambiguous_steps": coverage["ambiguous_steps"][:5],
        "duplicate_pattern_count": coverage["duplicate_pattern_count"],
        "duplicate_patterns": coverage["duplicate_patterns"][:5],
        "extracted_patterns": coverage["extracted_patterns"][:10],
        "step_matches": (coverage.get("step_matches") or [])[:10],
        "next_action": (
            "Implement exact step definitions for the missing steps."
            if coverage["missing_steps"]
            else (
                "Remove overlapping step definitions so each feature step matches only one implementation."
                if coverage["ambiguous_step_count"]
                else "All expected steps are covered."
            )
        ),
    }
    return _safe_json(data)


@tool("language_guard_tool")
def language_guard_tool(code: str, expected_language: str) -> str:
    """Validate that generated code uses only the expected language syntax and has no contamination.
    Call this when you suspect language mixing — e.g., Ruby syntax in a TypeScript file, or Java
    annotations in JavaScript. Catches issues before Docker execution.
    Returns JSON with keys: valid (bool), issues (list), severity, detected_language."""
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
    """Extract the code region surrounding a failing line for surgical patching.
    Call this when the error log contains a specific line number and you want to inspect only the
    failing area rather than the full file — reduces token usage for targeted fixes.
    Returns JSON with keys: snippet (str), start_line (int), end_line (int), error_line (int)."""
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
        project_step_examples_tool,
        focal_context_tool,
        assertion_plan_tool,
    ]


def get_generation_tools():
    return [
        extract_scenario_steps_tool,
        dependency_resolution_tool,
        project_step_examples_tool,
        focal_context_tool,
        assertion_plan_tool,
        language_guard_tool,
    ]


def get_correction_tools():
    return [
        error_classification_tool,
        patch_scope_tool,
        step_coverage_tool,
        project_step_examples_tool,
        focal_context_tool,
        assertion_plan_tool,
        language_guard_tool,
    ]

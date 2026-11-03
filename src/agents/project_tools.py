"""Ferramentas LangChain (@tool) e heurísticas de seleção para BrinAI/BDD."""

from __future__ import annotations

import json
import os
from contextvars import ContextVar
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from langchain_core.tools import tool

from src.core.codebase_context import CodebaseContextBuilder
from src.core.error_analysis import ErrorAnalysis
from src.core.language_validators import ValidationSeverity, validate_code
from src.core.project_info import extract_scenario_steps, is_no_system_code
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


# ═══════════════════════════════════════════════════════════════════════════
# Navegação de repositório dirigida pelo agente (repo grounding) + guard de
# contaminação.
#
# O contexto (raiz do repo + arquivo-alvo/ground-truth a ocultar) é INJETADO
# pelo pipeline — componente confiável que conhece o gabarito. A tool usa ISTO
# como fonte de verdade do guard e NUNCA confia numa raiz/target vindos do LLM.
# Fail-closed: se o contexto não foi injetado, a tool recusa (não lê nada).
# ═══════════════════════════════════════════════════════════════════════════

_ACTIVE_REPO_CONTEXT: ContextVar[Optional[dict]] = ContextVar(
    "brin_active_repo_context", default=None
)

# Diretórios sempre ocultos (dependências, build, artefatos).
_NAV_SKIP_DIRS = {
    ".git", "node_modules", "dist", "build", "coverage",
    ".pytest_cache", "__pycache__", "__mocks__", "vendor",
    ".gradle", "target", ".idea", ".vscode", ".tmp",
}

# CONTAMINAÇÃO: oculta-se APENAS o ground truth — o target_file que o agente
# deveria gerar. Outras step definitions do repo permanecem acessíveis: são
# contexto legítimo (às vezes uma step def próxima/similar ajuda), espelhando o
# que assistentes como Copilot/Cursor enxergam do repositório-alvo.


def set_active_repo_context(*, repo_root: str, target_file, language: str = "") -> None:
    """Injeta (pipeline confiável) a raiz do repo e o(s) arquivo(s)-resposta a ocultar.

    A repo_navigation_tool usa isto como fonte de verdade do guard de
    contaminação — nunca a raiz/target que o LLM eventualmente passe.
    """
    try:
        root = str(Path(repo_root).resolve()) if repo_root else ""
    except Exception:
        root = str(repo_root or "")
    targets = target_file if isinstance(target_file, (list, tuple, set)) else (target_file,)
    root_path = Path(root) if root else None
    denied_targets: set = set()
    for tf in targets:
        if not tf:
            continue
        try:
            denied_targets.add(str(Path(tf).resolve()))
        except Exception:
            denied_targets.add(str(tf))
        # target_file pode ser relativo: resolve TAMBÉM contra a raiz do repo,
        # senão o path não casaria com o que a navegação resolve (repo_root/rel)
        # e o ground truth vazaria. Ambas as interpretações vão ao denylist.
        try:
            if root_path is not None and not Path(tf).is_absolute():
                denied_targets.add(str((root_path / tf).resolve()))
        except Exception:
            pass
    _ACTIVE_REPO_CONTEXT.set({
        "repo_root": root,
        "denied_targets": denied_targets,
        "language": (language or "").lower(),
    })


def clear_active_repo_context() -> None:
    _ACTIVE_REPO_CONTEXT.set(None)
    _reset_semantic_index()


def get_active_repo_context() -> Optional[dict]:
    return _ACTIVE_REPO_CONTEXT.get()


def _nav_is_denied(resolved: Path, ctx: dict) -> Optional[str]:
    """Retorna o motivo da negação (str) ou None se o caminho é permitido."""
    root = ctx.get("repo_root") or ""
    rp = str(resolved)
    # 1) fora da raiz do repositório (proteção contra path traversal)
    if not root or not (rp == root or rp.startswith(root + os.sep)):
        return "outside the repository root"
    # 2) diretórios ignorados — checa só os componentes RELATIVOS à raiz. Se
    # usasse resolved.parts (absoluto), um ancestral chamado build/target/vendor
    # (comum em CI/Java) negaria o repositório inteiro silenciosamente.
    try:
        rel_parts = resolved.relative_to(Path(root)).parts
    except Exception:
        rel_parts = resolved.parts
    if any(part in _NAV_SKIP_DIRS for part in rel_parts):
        return "diretório ignorado"
    # 3) o arquivo-alvo (ground truth) — ÚNICO conteúdo ocultado por contaminação
    if rp in (ctx.get("denied_targets") or set()):
        return "arquivo-alvo (ground truth) — proibido"
    return None


def _nav_iter_files(root: Path, ctx: dict, suffixes: set, *, cap: int = 800) -> List[Path]:
    """Percorre o repo respeitando o guard de contaminação, filtrando por sufixo."""
    out: List[Path] = []
    try:
        for fp in root.rglob("*"):
            if len(out) >= cap:
                break
            if not fp.is_file() or fp.suffix.lower() not in suffixes:
                continue
            try:
                if _nav_is_denied(fp.resolve(), ctx):
                    continue
            except Exception:
                continue
            out.append(fp)
    except Exception:
        pass
    return out


# ── Localização estrutural (AST-lite): definições por linguagem via regex ────
_LANG_BY_SUFFIX = {
    ".ts": "ts", ".tsx": "ts", ".js": "ts", ".jsx": "ts", ".mjs": "ts", ".cjs": "ts",
    ".rb": "ruby", ".java": "java",
}

_SYMBOL_PATTERNS: Dict[str, List[Tuple[re.Pattern, str]]] = {
    "ts": [
        (re.compile(r"\b(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+(\w+)"), "class"),
        (re.compile(r"\b(?:export\s+)?interface\s+(\w+)"), "interface"),
        (re.compile(r"\b(?:export\s+)?type\s+(\w+)\s*="), "type"),
        (re.compile(r"\b(?:export\s+)?(?:async\s+)?function\s+(\w+)"), "function"),
        (re.compile(r"\b(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?\("), "function"),
        (re.compile(r"\b(?:router|app|api|route[rs]?)\.(get|post|put|patch|delete)\s*\(\s*[\"'`]([^\"'`]+)", re.IGNORECASE), "route"),
    ],
    "ruby": [
        (re.compile(r"\b(?:class|module)\s+([A-Z]\w*)"), "class"),
        (re.compile(r"\bdef\s+([\w?!]+)"), "method"),
        (re.compile(r"\b(get|post|put|patch|delete)\s+[\"']([^\"']+)", re.IGNORECASE), "route"),
    ],
    "java": [
        (re.compile(r"\b(?:public\s+|private\s+|protected\s+)?(?:abstract\s+)?(?:class|interface|enum)\s+(\w+)"), "class"),
        (re.compile(r"@(?:Get|Post|Put|Patch|Delete|Request)Mapping\s*\(\s*(?:value\s*=\s*)?[\"']([^\"']+)", re.IGNORECASE), "route"),
        (re.compile(r"\b(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?[\w<>\[\],.\s]+?\s+(\w+)\s*\([^;{]*\)\s*(?:throws[\w,\s.]+)?\{"), "method"),
    ],
}


# ── Índice semântico efêmero (em memória) do repo-alvo ───────────────────────
# Reusa o MESMO embedder do RAG (all-MiniLM); nada de Redis. Cache de uma raiz.
_SEM_EMBEDDER = None
_SEM_INDEX_CACHE: dict = {"repo_root": None, "chunks": None, "embeddings": None}


def _sem_embedder():
    global _SEM_EMBEDDER
    if _SEM_EMBEDDER is None:
        from src.rag.embeddings import EmbeddingGenerator
        _SEM_EMBEDDER = EmbeddingGenerator()
    return _SEM_EMBEDDER


def _reset_semantic_index() -> None:
    global _SEM_INDEX_CACHE
    _SEM_INDEX_CACHE = {"repo_root": None, "denied": None, "chunks": None, "embeddings": None}


def _build_semantic_chunks(root: Path, ctx: dict, *, window: int = 40, overlap: int = 10,
                           max_chunks: int = 1200) -> List[dict]:
    suffixes = {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".rb", ".java"}
    chunks: List[dict] = []
    step = max(1, window - overlap)
    for fp in _nav_iter_files(root, ctx, suffixes, cap=800):
        rel = str(fp.relative_to(root))
        lines = _safe_read_text(fp, max_chars=200_000).splitlines()
        for start in range(0, len(lines), step):
            block = lines[start:start + window]
            body = "\n".join(block).strip()
            if len(body) < 20:
                continue
            chunks.append({"file": rel, "start": start + 1, "end": start + len(block),
                           "text": f"// {rel}\n{body}"})
            if len(chunks) >= max_chunks:
                return chunks
    return chunks


def _normalize_language(language: str) -> str:
    lang = (language or "").lower()
    if lang == "nodejs":
        return "typescript"
    return lang


def _has_useful_system_context(system_code_summary: str) -> bool:
    summary = (system_code_summary or "").strip()
    return bool(not is_no_system_code(summary) and len(summary) >= 40)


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
    allowed_suffixes = {".ts", ".tsx", ".js", ".jsx", ".rb", ".java"}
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
    If the result includes recommended_reads, call repo_navigation_tool.read_file on the top
    one or two paths to inspect the complete existing code before writing.
    Returns JSON with keys: style_hints, common_signature_lines, examples, recommended_reads,
    support_hints, support_examples."""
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
                "recommended_reads": [],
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
            "recommended_reads": [],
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
        "recommended_reads": inspection.get("recommended_reads", [])[:4],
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


@tool("repo_navigation_tool")
def repo_navigation_tool(action: str, path: str = "", pattern: str = "") -> str:
    """Explore the TARGET REPOSITORY (the system under test) to generate steps grounded in the real API.

    Use this before writing code to discover what the project REALLY provides:
    routes/endpoints, services, helpers, World/support hooks, models, and available
    libraries (package.json / Gemfile / pom.xml / build.gradle). This prevents
    inventing missing imports/helpers and unnecessary mocks.

    action:
      - "list_dir": list entries at `path` (relative to repo root; ""/"." = root).
      - "grep": search regex `pattern` (case-insensitive) in code files under `path`
                (or the whole repo). Returns file:line:snippet.
      - "read_file": read the file at `path` with line numbers.

    IMPORTANT: only the TARGET FILE (the file you must generate; ground truth) is
    hidden. Other step definitions in the repo ARE accessible and may help as style
    and real API usage references, but do NOT copy them verbatim; adapt to the
    current scenario.
    """
    ctx = _ACTIVE_REPO_CONTEXT.get()
    if not ctx or not ctx.get("repo_root"):
        return _safe_json({"error": "navigation unavailable (repository context was not initialized)"})
    root = Path(ctx["repo_root"])
    action = (action or "").strip().lower()

    def _resolve(rel: str) -> Optional[Path]:
        try:
            return (root / (rel or "")).resolve()
        except Exception:
            return None

    if action == "list_dir":
        base = _resolve(path)
        if base is None:
            return _safe_json({"error": "invalid path", "path": path})
        if base != root:
            reason = _nav_is_denied(base, ctx)
            if reason:
                return _safe_json({"error": f"access denied: {reason}", "path": path})
        if not base.exists() or not base.is_dir():
            return _safe_json({"error": "directory not found", "path": path})
        entries: List[dict] = []
        try:
            children = sorted(base.iterdir(), key=lambda c: (c.is_file(), c.name.lower()))
        except Exception as e:
            return _safe_json({"error": f"listing failed: {e}", "path": path})
        for child in children:
            try:
                if _nav_is_denied(child.resolve(), ctx):
                    continue
            except Exception:
                continue
            is_dir = child.is_dir()
            entries.append({"name": child.name + ("/" if is_dir else ""), "type": "dir" if is_dir else "file"})
            if len(entries) >= 200:
                break
        rel = "." if base == root else str(base.relative_to(root))
        return _safe_json({"action": "list_dir", "path": rel, "entries": entries, "truncated": len(entries) >= 200})

    if action == "read_file":
        target = _resolve(path)
        if target is None:
            return _safe_json({"error": "invalid path", "path": path})
        reason = _nav_is_denied(target, ctx)
        if reason:
            return _safe_json({"error": f"access denied: {reason}", "path": path})
        if not target.exists() or not target.is_file():
            return _safe_json({"error": "file not found", "path": path})
        content = _safe_read_text(target)
        if not content.strip():
            return _safe_json({"error": "empty or binary file", "path": path})
        lines = content.splitlines()
        max_lines = 400
        numbered = [f"{i}\t{ln}" for i, ln in enumerate(lines[:max_lines], 1)]
        return _safe_json({
            "action": "read_file", "path": path,
            "lines_total": len(lines), "lines_shown": min(len(lines), max_lines),
            "truncated": len(lines) > max_lines, "content": "\n".join(numbered),
        })

    if action == "grep":
        if not (pattern or "").strip():
            return _safe_json({"error": "grep requires 'pattern' (regex)"})
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return _safe_json({"error": f"invalid regex: {e}"})
        base = _resolve(path) if path else root
        if base is None or not (str(base) == str(root) or str(base).startswith(str(root) + os.sep)):
            base = root
        scan_suffixes = {
            ".ts", ".tsx", ".js", ".jsx", ".rb", ".java",
            ".json", ".yml", ".yaml", ".xml", ".gradle", ".toml",
        }
        matches: List[dict] = []
        files_scanned = 0
        try:
            for fp in base.rglob("*"):
                if len(matches) >= 40 or files_scanned >= 800:
                    break
                if not fp.is_file() or fp.suffix.lower() not in scan_suffixes:
                    continue
                try:
                    if _nav_is_denied(fp.resolve(), ctx):
                        continue
                except Exception:
                    continue
                files_scanned += 1
                for i, ln in enumerate(_safe_read_text(fp, max_chars=200_000).splitlines(), 1):
                    if rx.search(ln):
                        matches.append({"file": str(fp.relative_to(root)), "line": i, "text": ln.strip()[:240]})
                        if len(matches) >= 40:
                            break
        except Exception as e:
            return _safe_json({"error": f"grep failed: {e}"})
        return _safe_json({
            "action": "grep", "pattern": pattern, "files_scanned": files_scanned,
            "matches": matches, "truncated": len(matches) >= 40,
        })

    return _safe_json({"error": f"unknown action: '{action}'. Use list_dir | grep | read_file."})


@tool("repo_symbols_tool")
def repo_symbols_tool(query: str = "", kind: str = "", max_results: int = 60) -> str:
    """Structural map of the target repo (AST/graph-like location without relying on exact words).

    Extracts DEFINITIONS from system code: classes, functions/methods, interfaces/types,
    and routes/endpoints (Express/Sinatra/Rails/Spring/Flask). Use it to quickly find
    the REAL signature/handler your step needs to call.

    - query: filters symbols whose name/signature contains the text (case-insensitive). "" = all.
    - kind:  "class" | "function" | "method" | "route" | "interface" | "type". "" = all.

    Returns {counts, symbols: [{name, kind, file, line, signature}], truncated}.
    Only the target file (ground truth) is omitted; other step definitions remain visible.
    """
    ctx = _ACTIVE_REPO_CONTEXT.get()
    if not ctx or not ctx.get("repo_root"):
        return _safe_json({"error": "index unavailable (repository context was not initialized)"})
    root = Path(ctx["repo_root"])
    q = (query or "").strip().lower()
    kind_filter = (kind or "").strip().lower()
    try:
        limit = max(1, min(int(max_results or 60), 200))
    except Exception:
        limit = 60

    symbols: List[dict] = []
    counts: Dict[str, int] = {}
    for fp in _nav_iter_files(root, ctx, set(_LANG_BY_SUFFIX.keys()), cap=800):
        patterns = _SYMBOL_PATTERNS.get(_LANG_BY_SUFFIX.get(fp.suffix.lower(), ""))
        if not patterns:
            continue
        rel = str(fp.relative_to(root))
        for i, raw in enumerate(_safe_read_text(fp, max_chars=200_000).splitlines(), 1):
            line = raw.strip()
            if not line or len(line) > 400:
                continue
            for rx, sym_kind in patterns:
                m = rx.search(line)
                if not m:
                    continue
                groups = [g for g in m.groups() if g]
                if not groups:
                    continue
                name = groups[-1] if sym_kind == "route" else groups[0]
                counts[sym_kind] = counts.get(sym_kind, 0) + 1
                if kind_filter and sym_kind != kind_filter:
                    break
                sig = line[:200]
                if q and q not in name.lower() and q not in sig.lower():
                    break
                symbols.append({"name": name, "kind": sym_kind, "file": rel, "line": i, "signature": sig})
                break
            if len(symbols) >= limit:
                break
        if len(symbols) >= limit:
            break
    return _safe_json({
        "action": "repo_symbols", "query": query, "kind": kind,
        "counts": counts, "symbols": symbols, "truncated": len(symbols) >= limit,
    })


def _repo_semantic_search(ctx: Optional[dict], query: str, top_k: int = 5) -> List[dict]:
    """Núcleo da busca semântica no repo-alvo (embeddings, índice em memória).

    Respeita ctx['denied_targets'] via _build_semantic_chunks → _nav_iter_files: o
    arquivo-alvo (ground truth) NUNCA é indexado. Retorna lista de
    {file, start, end, score, snippet}; [] se indisponível/sem contexto.

    NOTA: espelha a lógica de repo_semantic_search_tool (compartilham _SEM_INDEX_CACHE);
    manter em sync se a indexação mudar.
    """
    if not ctx or not ctx.get("repo_root") or not (query or "").strip():
        return []
    import numpy as np
    from src.rag.embeddings import batch_cosine_similarity

    root = Path(ctx["repo_root"])
    root_key = str(root)
    denied_key = frozenset(ctx.get("denied_targets") or ())

    global _SEM_INDEX_CACHE
    if (_SEM_INDEX_CACHE.get("repo_root") != root_key
            or _SEM_INDEX_CACHE.get("denied") != denied_key
            or _SEM_INDEX_CACHE.get("embeddings") is None):
        chunks = _build_semantic_chunks(root, ctx)
        if not chunks:
            _SEM_INDEX_CACHE = {"repo_root": root_key, "denied": denied_key, "chunks": [], "embeddings": None}
            return []
        embs = _sem_embedder().encode([c["text"] for c in chunks], show_progress=False, normalize=True)
        _SEM_INDEX_CACHE = {"repo_root": root_key, "denied": denied_key, "chunks": chunks, "embeddings": embs}

    chunks = _SEM_INDEX_CACHE["chunks"]
    embs = _SEM_INDEX_CACHE["embeddings"]
    if not chunks or embs is None or len(embs) == 0:
        return []

    q_emb = _sem_embedder().encode_single(query, normalize=True)
    sims = batch_cosine_similarity(q_emb, embs)
    k = max(1, min(int(top_k or 5), 10))
    order = list(np.argsort(sims)[::-1][:k])
    results: List[dict] = []
    for j in order:
        c = chunks[int(j)]
        snippet = c["text"]
        if len(snippet) > 1200:
            snippet = snippet[:1200] + "\n… (truncated)"
        results.append({
            "file": c["file"], "start": c["start"], "end": c["end"],
            "score": round(float(sims[int(j)]), 4), "snippet": snippet,
        })
    return results


def build_repo_semantic_block(query: str, *, top_k: int = 4, max_chars: int = 1600) -> str:
    """Bloco de contexto semântico do PRÓPRIO repo-alvo, para injeção quando RAG on.

    Reusa o guard de contaminação de _ACTIVE_REPO_CONTEXT (definido pelo pipeline via
    set_active_repo_context) — o arquivo-alvo NUNCA é indexado. Best-effort: '' se
    embeddings indisponíveis, sem contexto de repo, ou sem resultados.
    """
    ctx = _ACTIVE_REPO_CONTEXT.get()
    if not ctx or not ctx.get("repo_root"):
        return ""
    try:
        from src.core.prompt_context import format_repo_semantic_block
        results = _repo_semantic_search(ctx, query, top_k)
        return format_repo_semantic_block(results, max_chars=max_chars)
    except Exception:
        return ""


@tool("repo_semantic_search_tool")
def repo_semantic_search_tool(query: str, top_k: int = 5) -> str:
    """Semantic search (embeddings) over the target repo code: finds snippets conceptually
    related to your need even without exact word matches.

    Example: query="where the authentication token is validated" returns the real auth middleware.
    Uses the SAME embedding model as RAG (all-MiniLM), with an in-memory index built on
    demand for this repository. Only the target file (ground truth) is omitted.

    - query: natural-language description. top_k: number of snippets (1-10, default 5).
    Returns {results: [{file, start, end, score, snippet}]}. If embeddings are unavailable,
    returns a friendly error; then use repo_navigation_tool (grep) or repo_symbols_tool.
    """
    ctx = _ACTIVE_REPO_CONTEXT.get()
    if not ctx or not ctx.get("repo_root"):
        return _safe_json({"error": "search unavailable (repository context was not initialized)"})
    if not (query or "").strip():
        return _safe_json({"error": "empty query"})
    root = Path(ctx["repo_root"])
    root_key = str(root)
    # A chave do cache inclui denied_targets: dois cenários do MESMO repo (mesmo
    # snapshot_path) com target_file diferente NÃO podem reusar o índice um do
    # outro — senão o índice do 1º (que inclui o ground truth do 2º) vazaria a
    # resposta. Dentro de um mesmo snapshot o target é constante → cache reusado.
    denied_key = frozenset(ctx.get("denied_targets") or ())

    try:
        import numpy as np
        from src.rag.embeddings import batch_cosine_similarity
    except Exception as e:
        return _safe_json({"error": f"semantic search unavailable ({e}); use repo_navigation_tool (grep) or repo_symbols_tool"})

    global _SEM_INDEX_CACHE
    try:
        if (_SEM_INDEX_CACHE.get("repo_root") != root_key
                or _SEM_INDEX_CACHE.get("denied") != denied_key
                or _SEM_INDEX_CACHE.get("embeddings") is None):
            chunks = _build_semantic_chunks(root, ctx)
            if not chunks:
                _SEM_INDEX_CACHE = {"repo_root": root_key, "denied": denied_key, "chunks": [], "embeddings": None}
                return _safe_json({"action": "repo_semantic_search", "query": query, "results": [],
                                   "note": "no indexable code found"})
            embs = _sem_embedder().encode([c["text"] for c in chunks], show_progress=False, normalize=True)
            _SEM_INDEX_CACHE = {"repo_root": root_key, "denied": denied_key, "chunks": chunks, "embeddings": embs}

        chunks = _SEM_INDEX_CACHE["chunks"]
        embs = _SEM_INDEX_CACHE["embeddings"]
        if not chunks or embs is None or len(embs) == 0:
            return _safe_json({"action": "repo_semantic_search", "query": query, "results": []})

        q_emb = _sem_embedder().encode_single(query, normalize=True)
        sims = batch_cosine_similarity(q_emb, embs)
        k = max(1, min(int(top_k or 5), 10))
        order = list(np.argsort(sims)[::-1][:k])
        results = []
        for j in order:
            c = chunks[int(j)]
            snippet = c["text"]
            if len(snippet) > 1200:
                snippet = snippet[:1200] + "\n… (truncated)"
            results.append({
                "file": c["file"], "start": c["start"], "end": c["end"],
                "score": round(float(sims[int(j)]), 4), "snippet": snippet,
            })
        return _safe_json({"action": "repo_semantic_search", "query": query, "results": results})
    except Exception as e:
        return _safe_json({"error": f"semantic search failed: {e}; try repo_navigation_tool or repo_symbols_tool"})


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
        repo_navigation_tool,
        repo_symbols_tool,
        repo_semantic_search_tool,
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
        repo_navigation_tool,
        repo_symbols_tool,
        repo_semantic_search_tool,
    ]

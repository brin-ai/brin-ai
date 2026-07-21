"""
Coletor de métricas de efetividade.

Baseado no gwt-llms-research/approach, coleta métricas em 3 dimensões:
1. Compilation: validação sintática do código
2. Execution: resultados de testes (steps/scenarios passed)
3. Reproduction: comparação com código original (precision/recall/F1)

Essas métricas podem ser coletadas em tempo real durante o pipeline
ou usadas pelos graders no sistema de avaliação.

── REPRODUCTION (jul/2026) ────────────────────────────────────────────────
A reprodução é calculada SOMENTE sobre os steps que o `.feature` do snapshot
realmente exige. Isso é essencial porque um mesmo arquivo de step definitions
pode ser COMPARTILHADO por vários cenários e conter muito mais steps do que o
snapshot em questão precisa. O ground truth vem de:
  - feature_content          → padrões de step esperados pelo cenário
  - step_definition_matches  → mapeamento step-do-feature → definição original
  - step_definitions_files   → conteúdo original das definições (gabarito)
Algoritmo portado de gwt-llms-research/approach (src/core/effectiveness.py),
que é a referência correta; aqui muda apenas a arquitetura (retorna dict).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set

from src.utils.syntax_validators import validate_code_syntax_details


# ═══════════════════════════════════════════════════════════════════════════
# Estrutura de Effectiveness
# ═══════════════════════════════════════════════════════════════════════════

def init_effectiveness() -> Dict[str, Any]:
    """
    Inicializa estrutura de efetividade com valores padrão.

    Returns:
        Dict com estrutura completa de effectiveness
    """
    return {
        "compilation": None,
        "execution": {
            "status": "not_run",
            "steps_passed": 0,
            "steps_total": 0,
            "scenarios_passed": 0,
            "scenarios_total": 0,
        },
        "reproduction": {
            "step_definitions": [],
            "avg_precision": 0.0,
            "avg_recall": 0.0,
            "avg_f1": 0.0,
        }
    }


# ═══════════════════════════════════════════════════════════════════════════
# 1. COMPILATION METRICS
# ═══════════════════════════════════════════════════════════════════════════

def collect_compilation_metrics(
    code: str,
    language: str
) -> Dict[str, Any]:
    """
    Coleta métrica de compilação (validação sintática).

    Args:
        code: Código gerado a validar
        language: Linguagem do código

    Returns:
        Dict com: {"compilation": bool, "error_details": {...}}
    """
    if not code or not code.strip():
        return {
            "compilation": False,
            "error_details": {"compilation_error": "Código vazio"}
        }

    details = validate_code_syntax_details(code, language)
    is_valid = bool(details.get("is_valid", False))
    error_msg = str(details.get("error_message", "") or "")

    result = {
        "compilation": is_valid,
        "backend": details.get("backend"),
        "is_fallback": bool(details.get("is_fallback", False)),
    }

    if error_msg:
        result["error_details"] = {"compilation_error": error_msg}

    return result


# ═══════════════════════════════════════════════════════════════════════════
# 2. EXECUTION METRICS
# ═══════════════════════════════════════════════════════════════════════════

def collect_execution_metrics(
    cucumber_metrics: Optional[Dict[str, Any]] = None,
    test_passed: bool = False
) -> Dict[str, Any]:
    """
    Coleta métricas de execução a partir de resultados Cucumber.

    Args:
        cucumber_metrics: Métricas parseadas do output Cucumber
        test_passed: Se os testes passaram

    Returns:
        Dict com: {"execution": {...}}
    """
    exec_data = {
        "status": "not_run",
        "steps_passed": 0,
        "steps_total": 0,
        "scenarios_passed": 0,
        "scenarios_total": 0,
    }

    if not cucumber_metrics:
        return {"execution": exec_data}

    # Extrai dados de scenarios
    scenarios = cucumber_metrics.get("scenarios", {})
    if scenarios:
        exec_data["scenarios_passed"] = scenarios.get("passed", 0)
        exec_data["scenarios_total"] = scenarios.get("total", 0)

    # Extrai dados de steps
    steps = cucumber_metrics.get("steps", {})
    if steps:
        exec_data["steps_passed"] = steps.get("passed", 0)
        exec_data["steps_total"] = steps.get("total", 0)

    # Define status
    if test_passed and exec_data["steps_total"] > 0:
        exec_data["status"] = "completed"
    elif exec_data["steps_total"] > 0:
        exec_data["status"] = "failed"
    else:
        exec_data["status"] = "no_tests"

    return {"execution": exec_data}


# ═══════════════════════════════════════════════════════════════════════════
# 3. REPRODUCTION METRICS
# ═══════════════════════════════════════════════════════════════════════════
#
# Normalização de texto de step + extração de chamadas de função por step
# definition, para múltiplas linguagens. Portado de approach/src/core/
# effectiveness.py (referência correta).

_STEP_LINE_PATTERN = re.compile(r'^(Given|When|Then|And|But)\s+(.+)$', flags=re.IGNORECASE)
_STEP_TEXT_NORMALIZERS = (
    (re.compile(r"<[^>]+>"), "{}"),
    (re.compile(r"\{[^}]*\}"), "{}"),
    (re.compile(r'"(?:\\.|[^"\\])*"'), "{}"),
    (re.compile(r"'(?:\\.|[^'\\])*'"), "{}"),
    (re.compile(r"\b-?\d+(?:\.\d+)?\b"), "{}"),
)
_REGEX_CAPTURE_PATTERN = re.compile(r"\((?!\?:)(?:\\.|[^)])*\)")
_REGEX_CHARACTER_CLASS_PATTERN = re.compile(r"\[[^\]]+\](?:[+*?]|\{\d+(?:,\d*)?\})?")
_REGEX_TOKEN_PATTERN = re.compile(r"\\(?:d|w|s)(?:[+*?]|\{\d+(?:,\d*)?\})?")

# Palavras-chave e built-ins que NÃO contam como "chamada de função".
_CALL_KEYWORDS = {
    'if', 'for', 'while', 'switch', 'catch', 'with',
    'return', 'class', 'def', 'function', 'let', 'var', 'const',
    'try', 'finally', 'else', 'elif', 'unless', 'case', 'do',
    'break', 'continue', 'yield', 'import', 'from', 'export',
    'typeof', 'instanceof', 'new', 'delete', 'void', 'await', 'async',
}


def _normalize_step_expression_text(step_text: str) -> str:
    normalized = step_text.strip()

    if normalized.startswith("/") and "/" in normalized[1:]:
        last_slash = normalized.rfind("/")
        if last_slash > 0:
            normalized = normalized[1:last_slash]

    normalized = normalized.lstrip("^").rstrip("$")
    normalized = normalized.replace(r"\/", "/")
    normalized = normalized.replace(r"\"", '"').replace(r"\'", "'")
    normalized = re.sub(r"\\s[+*]?", " ", normalized)
    normalized = _REGEX_CAPTURE_PATTERN.sub("{}", normalized)
    normalized = _REGEX_CHARACTER_CLASS_PATTERN.sub("{}", normalized)
    normalized = _REGEX_TOKEN_PATTERN.sub("{}", normalized)
    normalized = re.sub(r"\\([.^$*+?()[\]{}|])", r"\1", normalized)
    normalized = re.sub(r"\{[A-Za-z_][A-Za-z0-9_]*\}", "{}", normalized)
    return normalized


def normalize_step_text(step_text: str) -> str:
    normalized = _normalize_step_expression_text(step_text)
    for pattern, replacement in _STEP_TEXT_NORMALIZERS:
        normalized = pattern.sub(replacement, normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def make_step_key(keyword: str, step_text: str) -> str:
    return f"{keyword.lower()}::{normalize_step_text(step_text)}"


def _normalize_step_keyword(keyword: str, previous_keyword: str = "") -> str:
    normalized = (keyword or "").strip().lower()
    if normalized in {"and", "but"}:
        return previous_keyword or normalized
    return normalized


def extract_expected_step_patterns(feature_content: str) -> Set[str]:
    """Padrões de step (given/when/then::texto-normalizado) exigidos pelo .feature.

    And/But herdam o tipo do step anterior.
    """
    patterns: Set[str] = set()
    previous_keyword = ""

    for raw_line in feature_content.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = _STEP_LINE_PATTERN.match(line)
        if not match:
            continue

        keyword, step_text = match.groups()
        keyword = keyword.lower()
        if keyword in {"and", "but"}:
            keyword = previous_keyword or keyword
        else:
            previous_keyword = keyword

        patterns.add(make_step_key(keyword, step_text))

    return patterns


def extract_step_patterns_from_code(code: str) -> Set[str]:
    step_calls = _extract_step_calls(code)
    return {
        key for key, value in step_calls.items()
        if value.get("keyword") in {"given", "when", "then"}
    }


def _line_number_for_offset(code: str, offset: int) -> int:
    return code.count("\n", 0, max(0, offset)) + 1


def _extract_braced_block(code: str, brace_index: int) -> str:
    if brace_index < 0 or brace_index >= len(code) or code[brace_index] != "{":
        return ""

    depth = 0
    start = brace_index + 1
    in_string = False
    string_char = ""
    escaped = False

    for idx in range(brace_index, len(code)):
        char = code[idx]

        if in_string:
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char == string_char:
                in_string = False
            continue

        if char in {"'", '"', "`"}:
            in_string = True
            string_char = char
            continue

        if char == "{":
            depth += 1
            continue

        if char == "}":
            depth -= 1
            if depth == 0:
                return code[start:idx]

    return code[start:]


def _extract_java_method_body(code: str, search_from: int) -> str:
    brace_index = code.find("{", search_from)
    if brace_index == -1:
        return ""
    return _extract_braced_block(code, brace_index)


def _extract_java_method_details(code: str, search_from: int) -> tuple[str, str, int]:
    method_pattern = re.compile(
        r'(?:public|private|protected)?\s*'
        r'(?:static\s+)?'
        r'(?:final\s+)?'
        r'(?:synchronized\s+)?'
        r'(?:<[^>]+>\s+)?'
        r'[\w<>\[\], ?]+\s+'
        r'([A-Za-z_][A-Za-z0-9_]*)\s*\(',
        flags=re.MULTILINE,
    )
    match = method_pattern.search(code, search_from)
    if not match:
        return "", _extract_java_method_body(code, search_from), 0

    method_name = match.group(1)
    method_line = _line_number_for_offset(code, match.start())
    body = _extract_java_method_body(code, match.end())
    return method_name, body, method_line


def _extract_ruby_step_body(code: str, start_idx: int) -> str:
    lines = code[start_idx:].splitlines()
    body_lines: List[str] = []
    depth = 1
    opener_pattern = re.compile(r"\b(do|if|unless|case|begin|class|module|def)\b")
    end_pattern = re.compile(r"\bend\b")

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        depth += len(opener_pattern.findall(stripped))
        depth -= len(end_pattern.findall(stripped))

        if depth <= 0:
            break

        body_lines.append(line)
        i += 1

    return "\n".join(body_lines)


def _extract_calls_from_body(code: str) -> Set[str]:
    """
    Extrai chamadas de funções do corpo de uma função/step.

    Procura por padrões: func_name(), obj.method(), etc. Remove strings e
    comentários para evitar false positives.
    """
    calls: Set[str] = set()

    code_clean = re.sub(r'["\'].*?["\']', '""', code, flags=re.DOTALL)
    code_clean = re.sub(r'#.*$', '', code_clean, flags=re.MULTILINE)
    code_clean = re.sub(r'//.*$', '', code_clean, flags=re.MULTILINE)
    code_clean = re.sub(r'/\*.*?\*/', '', code_clean, flags=re.DOTALL)

    call_patterns = [
        r'\b(\w+)\s*\(',  # func_name(
        r'\.(\w+)\s*\(',  # .method(
    ]

    for pattern in call_patterns:
        for match in re.finditer(pattern, code_clean):
            func_name = match.group(1)
            if func_name not in _CALL_KEYWORDS:
                calls.add(func_name)

    return calls


def _extract_step_call_entries(code: str, source_path: str = "") -> List[Dict[str, Any]]:
    """Extrai TODAS as step definitions (Given/When/Then/…) com seu texto,
    keyword, corpo e chamadas de função. Suporta JS/TS, Java e Ruby."""
    entries: List[Dict[str, Any]] = []

    js_step_pattern = re.compile(
        r'(Given|When|Then|Before|After(?:All|Step)?)\s*'
        r'\(\s*(?:(["\'])(.*?)\2|/((?:\\/|[^/])*)/[a-z]*)\s*,\s*'
        r'(?:async\s*)?(?:function\s*\([^)]*\)|\([^)]*\)\s*=>)\s*\{',
        flags=re.IGNORECASE | re.DOTALL,
    )
    java_step_pattern = re.compile(
        r'@(Given|When|Then|And|But|Before|After)\s*\(\s*(["\'])(.*?)\2\s*\)',
        flags=re.IGNORECASE | re.DOTALL,
    )
    ruby_step_pattern = re.compile(
        r'(Given|When|Then|And|But|Before|After)\s*'
        r'(?:'
        r'\(\s*(?:(["\'])(.*?)\2|/((?:\\/|[^/])*)/[a-z]*)\s*\)'
        r'|'
        r'(?:(["\'])(.*?)\5|/((?:\\/|[^/])*)/[a-z]*)'
        r')\s*do\b',
        flags=re.IGNORECASE | re.DOTALL,
    )

    for match in js_step_pattern.finditer(code):
        keyword = match.group(1).lower()
        step_text = match.group(3) or match.group(4) or ""
        body = _extract_braced_block(code, match.end() - 1)
        line_number = _line_number_for_offset(code, match.start())
        entries.append({
            "keyword": keyword,
            "text": step_text,
            "normalized_text": normalize_step_text(step_text),
            "calls": _extract_calls_from_body(body),
            "source_path": source_path,
            "line_number": line_number,
            "location_hint": f"{source_path}:{line_number}" if source_path else f"line:{line_number}",
        })

    for match in java_step_pattern.finditer(code):
        keyword = match.group(1).lower()
        step_text = match.group(3)
        method_name, body, method_line = _extract_java_method_details(code, match.end())
        entries.append({
            "keyword": keyword,
            "text": step_text,
            "normalized_text": normalize_step_text(step_text),
            "calls": _extract_calls_from_body(body),
            "source_path": source_path,
            "line_number": method_line or _line_number_for_offset(code, match.start()),
            "method_name": method_name,
            "location_hint": method_name or (
                f"{source_path}:{method_line}" if source_path and method_line else ""
            ),
        })

    for match in ruby_step_pattern.finditer(code):
        keyword = match.group(1).lower()
        step_text = next(
            value for value in (
                match.group(3),
                match.group(4),
                match.group(6),
                match.group(7),
            )
            if value is not None
        )
        step_body = _extract_ruby_step_body(code, match.end())
        line_number = _line_number_for_offset(code, match.start())
        entries.append({
            "keyword": keyword,
            "text": step_text,
            "normalized_text": normalize_step_text(step_text),
            "calls": _extract_calls_from_body(step_body),
            "source_path": source_path,
            "line_number": line_number,
            "location_hint": f"{source_path}:{line_number}" if source_path else f"line:{line_number}",
        })

    return entries


def _extract_step_calls(code: str) -> Dict[str, Dict[str, Any]]:
    """Mapa step-normalizado → {keyword, text, calls} para um trecho de código."""
    calls_by_step: Dict[str, Dict[str, Any]] = {}
    for entry in _extract_step_call_entries(code):
        keyword = entry.get("keyword", "")
        step_text = entry.get("text", "")
        calls_by_step[make_step_key(keyword, step_text)] = {
            "keyword": keyword,
            "text": step_text,
            "calls": entry.get("calls", set()),
        }
    return calls_by_step


def _index_step_call_entries(
    step_definition_files: Optional[List[Dict[str, Any]]],
) -> tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    entries_by_path: Dict[str, List[Dict[str, Any]]] = {}
    entries_by_name: Dict[str, List[Dict[str, Any]]] = {}

    for step_file in step_definition_files or []:
        if not isinstance(step_file, dict):
            continue
        path = step_file.get("path", "")
        name = step_file.get("name", "")
        content = step_file.get("content", "")
        if not content:
            continue

        entries = _extract_step_call_entries(content, source_path=path)
        if path:
            entries_by_path[path] = entries
        if name:
            entries_by_name[name] = entries

    return entries_by_path, entries_by_name


def _extract_method_name_from_match_location(match_location: str) -> str:
    match = re.search(r'\.([A-Za-z_][A-Za-z0-9_]*)\(', match_location or "")
    return match.group(1) if match else ""


def _entry_matches_location(entry: Dict[str, Any], match_location: str) -> bool:
    method_name = entry.get("method_name", "")
    if method_name and method_name in (match_location or ""):
        return True

    line_number = entry.get("line_number")
    if line_number and re.search(rf':{line_number}\b', match_location or ""):
        return True

    location_hint = entry.get("location_hint", "")
    return bool(location_hint and location_hint in (match_location or ""))


def _select_reference_entry(
    step_match: Dict[str, Any],
    candidate_entries: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    step_text = step_match.get("step_text", "")
    normalized_text = normalize_step_text(step_text)
    raw_keyword = (step_match.get("step_keyword") or "").strip().lower()
    match_location = step_match.get("match_location", "")

    text_matches = [
        entry for entry in candidate_entries
        if entry.get("normalized_text") == normalized_text
    ]
    if not text_matches:
        return None

    if len(text_matches) == 1:
        return text_matches[0]

    location_matches = [
        entry for entry in text_matches
        if _entry_matches_location(entry, match_location)
    ]
    if len(location_matches) == 1:
        return location_matches[0]
    if location_matches:
        return location_matches[0]

    exact_keyword_matches = [
        entry for entry in text_matches
        if entry.get("keyword") == raw_keyword
    ]
    if exact_keyword_matches:
        return exact_keyword_matches[0]

    method_name = _extract_method_name_from_match_location(match_location)
    if method_name:
        for entry in text_matches:
            if entry.get("method_name") == method_name:
                return entry

    return text_matches[0]


def _build_reference_step_calls(
    step_definition_matches: Optional[List[Dict[str, Any]]],
    step_definition_files: Optional[List[Dict[str, Any]]],
    expected_patterns: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Constrói o ground truth (step → chamadas originais) SOMENTE para os steps
    do feature, resolvendo cada match para a definição correta no arquivo."""
    if not step_definition_matches or not step_definition_files:
        return {}

    entries_by_path, entries_by_name = _index_step_call_entries(step_definition_files)
    reference_calls: Dict[str, Dict[str, Any]] = {}
    previous_keyword = ""

    for step_match in sorted(
        step_definition_matches,
        key=lambda item: (item.get("step_order", 0), item.get("step_text", "")),
    ):
        raw_keyword = (step_match.get("step_keyword") or "").strip().lower()
        canonical_keyword = _normalize_step_keyword(raw_keyword, previous_keyword)
        if canonical_keyword in {"given", "when", "then"}:
            previous_keyword = canonical_keyword

        step_text = step_match.get("step_text", "")
        step_key = make_step_key(canonical_keyword, step_text)
        if expected_patterns and step_key not in expected_patterns:
            continue

        step_definition = step_match.get("step_definition") or {}
        source_path = step_definition.get("path", "")
        source_name = step_definition.get("name", "")
        candidates = entries_by_path.get(source_path) or entries_by_name.get(source_name) or []
        selected_entry = _select_reference_entry(step_match, candidates)

        existing = reference_calls.get(step_key)
        if existing:
            existing["occurrences"] = existing.get("occurrences", 1) + 1
            continue

        calls = selected_entry.get("calls", set()) if selected_entry else set()
        implementation_keyword = selected_entry.get("keyword", raw_keyword) if selected_entry else raw_keyword
        reference_calls[step_key] = {
            "keyword": canonical_keyword,
            "feature_keyword": canonical_keyword,
            "implementation_keyword": implementation_keyword,
            "text": step_text,
            "normalized_text": normalize_step_text(step_text),
            "calls": calls,
            "source_step_definition": source_path or source_name,
            "match_location": step_match.get("match_location", ""),
            "step_order": step_match.get("step_order"),
            "occurrences": 1,
        }

    return reference_calls


def _resolve_generated_step_key(
    entry: Dict[str, Any],
    reference_by_text: Dict[str, List[str]],
    expected_patterns: Set[str],
    previous_keyword: str,
) -> str:
    raw_keyword = entry.get("keyword", "")
    step_text = entry.get("text", "")
    normalized_text = entry.get("normalized_text", normalize_step_text(step_text))
    raw_key = make_step_key(raw_keyword, step_text)
    if not expected_patterns:
        return raw_key

    if raw_key in expected_patterns:
        return raw_key

    canonical_keyword = _normalize_step_keyword(raw_keyword, previous_keyword)
    canonical_key = make_step_key(canonical_keyword, step_text)
    if canonical_key in expected_patterns:
        return canonical_key

    candidates = reference_by_text.get(normalized_text, [])
    if len(candidates) == 1:
        return candidates[0]

    keyword_candidates = [key for key in candidates if key.startswith(f"{canonical_keyword}::")]
    if len(keyword_candidates) == 1:
        return keyword_candidates[0]

    raw_keyword_candidates = [key for key in candidates if key.startswith(f"{raw_keyword}::")]
    if len(raw_keyword_candidates) == 1:
        return raw_keyword_candidates[0]

    return raw_key


def _build_generated_step_calls(
    generated_code: str,
    reference_steps: Optional[Dict[str, Dict[str, Any]]] = None,
    expected_patterns: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    entries = _extract_step_call_entries(generated_code)
    expected_patterns = expected_patterns or set()
    reference_by_text: Dict[str, List[str]] = {}

    for step_key, step_info in (reference_steps or {}).items():
        normalized_text = step_info.get("normalized_text", "")
        if normalized_text:
            reference_by_text.setdefault(normalized_text, []).append(step_key)

    aggregated: Dict[str, Dict[str, Any]] = {}
    previous_keyword = ""
    for entry in entries:
        resolved_key = _resolve_generated_step_key(
            entry,
            reference_by_text=reference_by_text,
            expected_patterns=expected_patterns,
            previous_keyword=previous_keyword,
        )
        raw_keyword = entry.get("keyword", "")
        canonical_keyword = _normalize_step_keyword(raw_keyword, previous_keyword)
        if canonical_keyword in {"given", "when", "then"}:
            previous_keyword = canonical_keyword

        if expected_patterns and resolved_key not in expected_patterns:
            continue

        current = aggregated.setdefault(resolved_key, {
            "keyword": canonical_keyword,
            "text": entry.get("text", ""),
            "calls": set(),
        })
        current["calls"] |= entry.get("calls", set())

    return aggregated


def collect_reproduction_metrics(
    generated_code: str,
    original_code: Optional[str] = None,
    language: str = "nodejs",
    *,
    feature_content: str = "",
    step_definition_matches: Optional[List[Dict[str, Any]]] = None,
    step_definition_files: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Coleta métricas de reprodução comparando código gerado com o ground truth.

    A reprodução mede quanto o código gerado reproduz o COMPORTAMENTO das step
    definitions originais, comparando as funções chamadas dentro de cada step.
    O conjunto de steps avaliado é SEMPRE restrito ao que o `.feature` do
    snapshot exige (via feature_content / step_definition_matches), mesmo quando
    o arquivo original é compartilhado e contém steps a mais.

    Para cada step definition (do feature):
      1. Identifica o texto do step e o normaliza (parâmetros → {})
      2. Extrai as funções chamadas dentro do corpo do step (original vs gerado)
      3. Calcula precision, recall e F1

    Precision: das chamadas no código gerado, quantas existem no original?
    Recall:    das chamadas no original, quantas foram reproduzidas?
    F1:        média harmônica.

    Args:
        generated_code: Código gerado pelo agente
        original_code: Conteúdo original do arquivo-ALVO (fallback quando não há
            step_definition_matches). Deve ser o `snapshot_step_definition_file`.
        language: Linguagem (informativo; a extração é agnóstica).
        feature_content: Conteúdo do .feature → restringe aos steps necessários.
        step_definition_matches: Mapeamento step-do-feature → definição original.
        step_definition_files: Arquivos de definições originais (com `content`).

    Returns:
        Dict com: {"reproduction": {...}}
    """
    repro_data = {
        "step_definitions": [],
        "avg_precision": 0.0,
        "avg_recall": 0.0,
        "avg_f1": 0.0,
    }

    if not generated_code:
        return {"reproduction": repro_data}

    feature_expected_patterns = (
        extract_expected_step_patterns(feature_content) if feature_content else set()
    )

    # Ground truth preferencial: matches do feature → definições originais.
    original_calls = _build_reference_step_calls(
        step_definition_matches=step_definition_matches,
        step_definition_files=step_definition_files,
        expected_patterns=None,
    )

    # Fallback: extrair do arquivo-alvo, filtrando pelos steps do feature.
    if not original_calls and original_code:
        original_calls = _extract_step_calls(original_code)
        if feature_expected_patterns:
            original_calls = {
                key: value for key, value in original_calls.items()
                if key in feature_expected_patterns
            }

    if not original_calls:
        return {"reproduction": repro_data}

    expected_patterns = set(original_calls.keys()) or feature_expected_patterns

    generated_calls = _build_generated_step_calls(
        generated_code,
        reference_steps=original_calls,
        expected_patterns=expected_patterns,
    )

    step_defs = []
    total_precision = 0.0
    total_recall = 0.0
    total_f1 = 0.0

    for step_key, original_step in original_calls.items():
        original_func_calls = original_step.get("calls", set())
        generated_step = generated_calls.get(step_key, {})
        generated_step_present = step_key in generated_calls
        generated_func_calls = generated_step.get("calls", set())

        if not generated_step_present:
            # Step exigido pelo feature mas ausente no gerado → falha total.
            precision = 0.0
            recall = 0.0
            f1 = 0.0
        elif not generated_func_calls and not original_func_calls:
            # Ambos sem chamadas, mas o step existe e preserva a estrutura.
            precision = 1.0
            recall = 1.0
            f1 = 1.0
        elif not generated_func_calls:
            precision = 0.0
            recall = 0.0
            f1 = 0.0
        else:
            if generated_func_calls:
                matches = len(original_func_calls & generated_func_calls)
                precision = matches / len(generated_func_calls)
            else:
                precision = 0.0

            if original_func_calls:
                matches = len(original_func_calls & generated_func_calls)
                recall = matches / len(original_func_calls)
            else:
                recall = 1.0 if not generated_func_calls else 0.0

            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0.0

        step_defs.append({
            "name": original_step.get("text", step_key),
            "step_key": step_key,
            "feature_keyword": original_step.get("feature_keyword", original_step.get("keyword", "")),
            "implementation_keyword": original_step.get("implementation_keyword", original_step.get("keyword", "")),
            "source_step_definition": original_step.get("source_step_definition", ""),
            "match_location": original_step.get("match_location", ""),
            "generated_step_present": generated_step_present,
            "original_calls": sorted(original_func_calls),
            "generated_calls": sorted(generated_func_calls),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        })

        total_precision += precision
        total_recall += recall
        total_f1 += f1

    if step_defs:
        n = len(step_defs)
        repro_data["step_definitions"] = step_defs
        repro_data["avg_precision"] = round(total_precision / n, 3)
        repro_data["avg_recall"] = round(total_recall / n, 3)
        repro_data["avg_f1"] = round(total_f1 / n, 3)

    return {"reproduction": repro_data}

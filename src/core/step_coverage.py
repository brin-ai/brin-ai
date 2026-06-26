"""
Helpers determinísticos para cobertura/extração de step definitions.

Usado por:
- UnifiedStepsAgent (gate local de completude)
- PreExecutionGate (verificação antes do Docker)
- Evals/graders futuros
"""

from __future__ import annotations

import re
from typing import Dict, List


def count_step_definitions(code: str, language: str) -> int:
    lang = (language or "").lower()
    if lang in ("typescript", "javascript", "nodejs"):
        return len(re.findall(r"\b(?:Given|When|Then|And|But|defineStep)\s*\(", code))
    if lang == "ruby":
        return len(
            re.findall(
                r"^\s*(?:Given|When|Then|And|But)\b.*\bdo\b",
                code,
                flags=re.MULTILINE,
            )
        )
    if lang == "java":
        return len(re.findall(r"^\s*@(?:Given|When|Then|And|But)\s*\(", code, flags=re.MULTILINE))
    if lang == "python":
        return len(re.findall(r"^\s*@(?:given|when|then|step)\s*\(", code, flags=re.MULTILINE | re.IGNORECASE))
    return 0


def _dedupe_preserve_order(values: List[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _normalize_pattern(pattern: str) -> str:
    normalized = re.sub(r"\s+", " ", (pattern or "").strip()).lower()
    return normalized.lstrip("^").rstrip("$")


_STEP_ATTACHMENT_RE = re.compile(r"\s+\[(?:DataTable|DocString)\]\s*$", re.IGNORECASE)


def strip_step_attachment(text: str) -> str:
    """Remove metadata added by ProjectInfo for Cucumber attachments.

    `[DataTable]` and `[DocString]` describe the implementation signature, but
    they are not part of the Gherkin step text that Cucumber matches.
    """
    return _STEP_ATTACHMENT_RE.sub("", _normalize_step_text(text))


def _normalize_step_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _strip_step_keyword(text: str) -> str:
    return re.sub(
        r"^(given|when|then|and|but)\s+",
        "",
        strip_step_attachment(text),
        flags=re.IGNORECASE,
    )


def _looks_like_regex(pattern: str) -> bool:
    return bool(re.search(r"(\\.|[()[\]|]|\.\*|\.\+|\+\?|\*\?)", pattern or ""))


def _unescape_quoted_pattern(pattern: str) -> str:
    return (
        (pattern or "")
        .replace(r"\'", "'")
        .replace(r'\"', '"')
        .replace(r"\`", "`")
    )


def extract_step_patterns(code: str, language: str) -> List[str]:
    lang = (language or "").lower()
    patterns: List[str] = []

    if lang in ("typescript", "javascript", "nodejs"):
        string_re = re.compile(
            r"""(?:Given|When|Then|And|But|defineStep)\s*\(\s*(?P<quote>['"`])(?P<pattern>(?:\\.|(?!(?P=quote)).)*)(?P=quote)""",
            re.MULTILINE,
        )
        regex_re = re.compile(
            r"""(?:Given|When|Then|And|But|defineStep)\s*\(\s*/\^?([^/]+?)\$?/""",
            re.MULTILINE,
        )
        patterns.extend(_unescape_quoted_pattern(m.group("pattern")) for m in string_re.finditer(code))
        patterns.extend(m.group(1) for m in regex_re.finditer(code))
        return patterns

    if lang == "ruby":
        string_res = [
            re.compile(
                r"""(?:Given|When|Then|And|But)\s*(?:\(\s*)?(?P<quote>['"])(?P<pattern>(?:\\.|(?!(?P=quote)).)*)(?P=quote)(?:\s*\))?\s+do\b""",
                re.MULTILINE,
            ),
        ]
        regex_res = [
            re.compile(r"""(?:Given|When|Then|And|But)\s+/\^?([^/]+?)\$?/""", re.MULTILINE),
            re.compile(r"""(?:Given|When|Then|And|But)\s*\(\s*/\^?([^/]+?)\$?/\s*\)\s*do\b""", re.MULTILINE),
        ]
        for pattern_re in string_res + regex_res:
            for match in pattern_re.finditer(code):
                if "pattern" in match.groupdict():
                    patterns.append(_unescape_quoted_pattern(match.group("pattern")))
                else:
                    patterns.append(match.group(1))
        return patterns

    if lang == "java":
        annotation_re = re.compile(
            r'@(?:Given|When|Then|And|But)\s*\(\s*"((?:\\.|[^"])*)"',
            re.MULTILINE,
        )
        for match in annotation_re.finditer(code):
            patterns.append(_unescape_quoted_pattern(match.group(1)).lstrip("^").rstrip("$"))
        return patterns

    if lang == "python":
        decorator_re = re.compile(
            r"""@(?:given|when|then|step)\s*\(\s*(?P<quote>['"])(?P<pattern>(?:\\.|(?!(?P=quote)).)*)(?P=quote)""",
            re.MULTILINE | re.IGNORECASE,
        )
        patterns.extend(_unescape_quoted_pattern(m.group("pattern")) for m in decorator_re.finditer(code))
        return patterns

    return patterns


def step_pattern_matches(expected_step: str, step_pattern: str) -> bool:
    expected_text = _strip_step_keyword(expected_step)
    pattern_text = _strip_step_keyword(step_pattern).lstrip("^").rstrip("$")
    if not expected_text or not pattern_text:
        return False
    if pattern_text.lower() == expected_text.lower():
        return True

    def _build_candidate(pat: str) -> str:
        """Escape + replace Cucumber expressions with equivalent regexes."""
        c = re.escape(pat)
        c = c.replace(r"\{", "{").replace(r"\}", "}")
        # {string} matches quoted OR unquoted tokens (in BDD, {string} requires quotes
        # in the feature file, but we allow unquoted as a lenient fallback so that
        # valid parameterized steps aren't rejected by the coverage gate).
        substitutions = [
            (re.compile(r"\{string\}"), r'(?:"[^"\']*"|\'[^"\']*\'|\S+)'),
            (re.compile(r"\{int\}"),    r"-?\d+"),
            (re.compile(r"\{float\}"),  r"-?[\d]+(?:[\.,]\d+)?"),
            (re.compile(r"\{word\}"),   r"\w+"),
            (re.compile(r"\{[^}]+\}"),  r".+"),
        ]
        for expr_re, repl in substitutions:
            c = expr_re.sub(lambda _m, r=repl: r, c)
        return c

    candidate = _build_candidate(pattern_text)
    try:
        compiled = re.compile(candidate, re.IGNORECASE)
        if compiled.fullmatch(expected_text):
            return True
    except re.error:
        pass

    # Also try matching with quotes stripped from expected (handles steps where the
    # feature has "value" but pattern uses literal value without quotes).
    expected_no_quotes = re.sub(r'["\']([^"\']+)["\']', r'\1', expected_text)
    if expected_no_quotes != expected_text:
        try:
            if re.compile(candidate, re.IGNORECASE).fullmatch(expected_no_quotes):
                return True
        except re.error:
            pass

    if _looks_like_regex(pattern_text):
        try:
            if re.fullmatch(pattern_text, expected_text, re.IGNORECASE):
                return True
        except re.error:
            pass

    # Normalized fallback: remove quoted strings and Cucumber params, compare skeleton
    norm_expected = re.sub(r'["\'][^"\']*["\']', "", expected_text).lower().strip()
    norm_expected = re.sub(r"\s+", " ", norm_expected)
    norm_pattern  = re.sub(r"\{[^}]+\}", "", pattern_text).lower().strip()
    norm_pattern  = re.sub(r"[\\^$()\[\]+?.*|]", "", norm_pattern).strip()
    norm_pattern  = re.sub(r"\s+", " ", norm_pattern)
    return bool(norm_pattern and norm_pattern == norm_expected)


def count_covered_expected_steps(expected_steps: List[str], code: str, language: str) -> int:
    patterns = extract_step_patterns(code, language)
    covered = 0
    for step in expected_steps or []:
        if any(step_pattern_matches(step, pattern) for pattern in patterns):
            covered += 1
    return covered


def compute_step_coverage(expected_steps: List[str], code: str, language: str) -> Dict[str, object]:
    patterns = extract_step_patterns(code, language)
    expected = expected_steps or []
    missing_steps: List[str] = []
    ambiguous_steps: List[Dict[str, object]] = []
    step_matches: List[Dict[str, object]] = []
    covering_patterns: List[str] = []

    for step in expected:
        raw_matching_patterns = [pattern for pattern in patterns if step_pattern_matches(step, pattern)]
        unique_matching_patterns = _dedupe_preserve_order(raw_matching_patterns)
        if raw_matching_patterns:
            covering_patterns.extend(unique_matching_patterns)
        else:
            missing_steps.append(step)
        if len(unique_matching_patterns) > 1:
            ambiguous_steps.append(
                {
                    "step": step,
                    "match_count": len(unique_matching_patterns),
                    "matching_patterns": unique_matching_patterns[:5],
                }
            )
        step_matches.append(
            {
                "step": step,
                "matched": bool(raw_matching_patterns),
                "match_count": len(unique_matching_patterns),
                "matching_patterns": unique_matching_patterns[:5],
            }
        )

    duplicate_patterns: List[Dict[str, object]] = []
    normalized_counts: Dict[str, List[str]] = {}
    for pattern in patterns:
        key = _normalize_pattern(pattern)
        if not key:
            continue
        bucket = normalized_counts.setdefault(key, [])
        bucket.append(pattern)
    for normalized, raw_patterns in normalized_counts.items():
        if len(raw_patterns) <= 1:
            continue
        duplicate_patterns.append(
            {
                "normalized_pattern": normalized,
                "count": len(raw_patterns),
                "patterns": _dedupe_preserve_order(raw_patterns)[:5],
            }
        )

    expected_count = len(expected_steps or [])
    covered_count = expected_count - len(missing_steps)
    return {
        "expected_steps": expected_count,
        "detected_step_definitions": count_step_definitions(code, language),
        "covered_steps": covered_count,
        "coverage_ratio": (covered_count / expected_count) if expected_count else 1.0,
        "missing_steps": missing_steps,
        "extracted_patterns": patterns,
        "covering_pattern_count": len(_dedupe_preserve_order(covering_patterns)),
        "ambiguous_step_count": len(ambiguous_steps),
        "ambiguous_steps": ambiguous_steps,
        "duplicate_pattern_count": len(duplicate_patterns),
        "duplicate_patterns": duplicate_patterns,
        "step_matches": step_matches,
    }

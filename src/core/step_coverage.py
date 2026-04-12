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


def extract_step_patterns(code: str, language: str) -> List[str]:
    lang = (language or "").lower()
    patterns: List[str] = []

    if lang in ("typescript", "javascript", "nodejs"):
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

    if lang == "ruby":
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

    if lang == "java":
        annotation_re = re.compile(
            r'@(?:Given|When|Then|And|But)\s*\(\s*"([^"]+)"',
            re.MULTILINE,
        )
        for match in annotation_re.finditer(code):
            patterns.append(match.group(1).lstrip("^").rstrip("$"))
        return patterns

    if lang == "python":
        decorator_re = re.compile(
            r"""@(?:given|when|then|step)\s*\(\s*['"]([^'"]+)['"]""",
            re.MULTILINE | re.IGNORECASE,
        )
        patterns.extend(m.group(1) for m in decorator_re.finditer(code))
        return patterns

    return patterns


def step_pattern_matches(expected_step: str, step_pattern: str) -> bool:
    expected_text = re.sub(
        r"^(given|when|then|and|but)\s+",
        "",
        expected_step.strip(),
        flags=re.IGNORECASE,
    )
    pattern_text = step_pattern.strip()
    if not expected_text or not pattern_text:
        return False

    candidate = re.escape(pattern_text)
    candidate = candidate.replace(r"\{", "{").replace(r"\}", "}")
    substitutions = [
        (re.compile(r"\{string\}"), r'["\'][^"\']*["\']'),
        (re.compile(r"\{int\}"), r"\d+"),
        (re.compile(r"\{float\}"), r"[\d.]+"),
        (re.compile(r"\{word\}"), r"\w+"),
        (re.compile(r"\{[^}]+\}"), r".+"),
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

    norm_expected = re.sub(r'"[^"]*"', "", expected_text).lower().strip()
    norm_pattern = re.sub(r"\{[^}]+\}", "", pattern_text).lower().strip()
    norm_pattern = re.sub(r"[\\^$()\[\]+?.*|]", "", norm_pattern).strip()
    return bool(norm_pattern and len(norm_pattern) >= 4 and norm_pattern in norm_expected)


def count_covered_expected_steps(expected_steps: List[str], code: str, language: str) -> int:
    patterns = extract_step_patterns(code, language)
    covered = 0
    for step in expected_steps or []:
        if any(step_pattern_matches(step, pattern) for pattern in patterns):
            covered += 1
    return covered


def compute_step_coverage(expected_steps: List[str], code: str, language: str) -> Dict[str, object]:
    patterns = extract_step_patterns(code, language)
    missing_steps = [
        step for step in (expected_steps or [])
        if not any(step_pattern_matches(step, pattern) for pattern in patterns)
    ]
    expected_count = len(expected_steps or [])
    covered_count = expected_count - len(missing_steps)
    return {
        "expected_steps": expected_count,
        "detected_step_definitions": count_step_definitions(code, language),
        "covered_steps": covered_count,
        "coverage_ratio": (covered_count / expected_count) if expected_count else 1.0,
        "missing_steps": missing_steps,
        "extracted_patterns": patterns,
    }

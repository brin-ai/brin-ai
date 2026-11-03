"""Mapa cop RuboCop → orientação concreta de correção (puro Python, sem rodar rubocop).

Conhecendo o cop que reprovou, damos ao correction agent uma instrução ESPECÍFICA em vez
de um genérico "conserte o lint". Divisão honesta:
- Cops mecânicos (LineLength, TrailingWhitespace, magic comment) o gate já conserta
  determinísticamente.
- Cops SEMÂNTICOS (Lint/SuppressedException, Metrics/*) NÃO são auto-corrigíveis por
  ninguém — nem por `rubocop -a`. Só o modelo resolve, então guiamos com precisão.

Extensível: para cobrir um cop novo, basta acrescentar uma linha em `_GUIDANCE`.
"""

from __future__ import annotations

import re
from typing import List

_COP_RE = re.compile(
    r"\b(Layout|Style|Lint|Metrics|Naming|Security|Bundler|Gemspec)/([A-Za-z0-9_]+)"
)

# LineLength fica de fora: é tratado com as linhas/limite EXATOS extraídos da ofensa e
# pelo quebrador determinístico do gate (ruby_line_wrapper).
_EXCLUDE = {"Layout/LineLength"}

_GUIDANCE = {
    "Lint/SuppressedException":
        "an empty `rescue` HIDES errors; remove the block if it is unnecessary, "
        "or do real work in the rescue (for example, re-locate the element and run the "
        "fallback), or re-raise with `raise`; do not use broad `rescue StandardError` "
        "or an empty/comment-only body.",
    "Style/RescueModifier":
        "replace inline `expr rescue value` with an explicit begin/rescue/end block.",
    "Metrics/MethodLength":
        "method/step is too long; extract helpers or delegate to World/support. A step "
        "should be short and delegating.",
    "Metrics/AbcSize":
        "too many assignments/calls/branches; split into small named helpers.",
    "Metrics/CyclomaticComplexity":
        "too many paths; simplify with guard clauses and helpers, and avoid nested conditionals.",
    "Metrics/PerceivedComplexity":
        "logic is hard to follow; break it into small named methods.",
    "Metrics/BlockLength":
        "block is too long; extract part of it into a helper method.",
    "Style/FrozenStringLiteralComment":
        "add `# frozen_string_literal: true` as the FIRST line, followed by a blank line.",
    "Layout/TrailingWhitespace":
        "remove trailing whitespace at the end of lines.",
    "Layout/TrailingEmptyLines":
        "end the file with exactly one newline and no extra blank lines.",
    "Naming/MethodParameterName":
        "use parameter names with >= 3 characters (for example `element`, not `el`).",
    "Lint/UnusedMethodArgument":
        "prefix the unused argument with `_` or remove it.",
    "Lint/UnusedBlockArgument":
        "prefix the unused block parameter with `_` (for example `|_arg|`) or remove it.",
    "Lint/UselessAssignment":
        "remove the unused local variable or actually use it.",
    "Style/Documentation":
        "add a class/module comment at the top (this cop is often disabled in test suites; "
        "if so, ignore it).",
    "Style/StringLiterals":
        "use the project's quote style consistently (usually single quotes unless interpolation is needed).",
    "Layout/IndentationWidth":
        "use 2-space indentation consistently.",
    "Layout/IndentationConsistency":
        "keep indentation consistent (2 spaces).",
    "Layout/EmptyLinesAroundBlockBody":
        "do not leave a blank line immediately after opening or immediately before closing the block.",
}


def rubocop_cop_guidance(error_log: str) -> List[str]:
    """Orientação concreta para cada cop RuboCop CONHECIDO presente no log (dedup, ordem
    de aparição). Cops desconhecidos são ignorados (não inventamos correção)."""
    lines: List[str] = []
    seen = set()
    for match in _COP_RE.finditer(error_log or ""):
        cop = f"{match.group(1)}/{match.group(2)}"
        if cop in seen or cop in _EXCLUDE:
            continue
        seen.add(cop)
        guidance = _GUIDANCE.get(cop)
        if guidance:
            lines.append(f"- {cop}: {guidance}")
    return lines

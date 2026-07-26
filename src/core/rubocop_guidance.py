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
        "um `rescue` vazio ESCONDE erros — remova o bloco se ele não for necessário, "
        "ou faça trabalho real no rescue (ex.: re-localizar o elemento e executar o "
        "fallback), ou re-lance com `raise`; não use `rescue StandardError` amplo nem "
        "corpo vazio/comentário-only.",
    "Style/RescueModifier":
        "troque o `expr rescue valor` inline por um bloco begin/rescue/end explícito.",
    "Metrics/MethodLength":
        "método/step longo demais — extraia helpers ou delegue ao World/support; um step "
        "deve ser curto e delegar.",
    "Metrics/AbcSize":
        "muita atribuição/chamada/ramificação — divida em helpers pequenos e nomeados.",
    "Metrics/CyclomaticComplexity":
        "muitos caminhos — simplifique com guard clauses e helpers; evite condicionais aninhadas.",
    "Metrics/PerceivedComplexity":
        "lógica difícil de seguir — quebre em métodos pequenos e nomeados.",
    "Metrics/BlockLength":
        "bloco longo demais — extraia parte para um método auxiliar.",
    "Style/FrozenStringLiteralComment":
        "adicione `# frozen_string_literal: true` como PRIMEIRA linha, seguida de uma linha em branco.",
    "Layout/TrailingWhitespace":
        "remova os espaços em branco no fim das linhas.",
    "Layout/TrailingEmptyLines":
        "termine o arquivo com exatamente uma quebra de linha, sem linhas em branco extras.",
    "Naming/MethodParameterName":
        "use nomes de parâmetro com >= 3 caracteres (ex.: `element`, não `el`).",
    "Lint/UnusedMethodArgument":
        "prefixe o argumento não usado com `_` ou remova-o.",
    "Lint/UnusedBlockArgument":
        "prefixe o parâmetro de bloco não usado com `_` (ex.: `|_arg|`) ou remova-o.",
    "Lint/UselessAssignment":
        "remova a variável local não usada ou de fato utilize-a.",
    "Style/Documentation":
        "adicione um comentário de classe/módulo no topo (este cop costuma ser desabilitado "
        "em suites de teste — se for o caso, apenas ignore).",
    "Style/StringLiterals":
        "use o estilo de aspas do projeto de forma consistente (normalmente aspas simples, "
        "salvo quando há interpolação).",
    "Layout/IndentationWidth":
        "use indentação de 2 espaços de forma consistente.",
    "Layout/IndentationConsistency":
        "mantenha a indentação consistente (2 espaços).",
    "Layout/EmptyLinesAroundBlockBody":
        "não deixe linha em branco logo após abrir nem logo antes de fechar o bloco.",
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

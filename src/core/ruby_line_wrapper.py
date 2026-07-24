"""Quebra determinística de linhas Ruby longas (Layout/LineLength) — puro Python.

Conhecendo o limite (do lint_profile: config ou default), quebra a LISTA DE
ARGUMENTOS de uma chamada de método que estoura o limite, nas vírgulas de TOPO,
alinhando a continuação sob o 1º argumento (estilo default do RuboCop
`ArgumentAlignment: with_first_argument`).

NÃO roda rubocop nem Docker — é código no pipeline. É CONSERVADOR de propósito:
- Usa a máscara de strings/comentários/heredoc (mask_strings_and_comments) para achar
  parênteses e vírgulas REAIS (nunca dentro de string) e para PULAR corpo de heredoc.
- Só reescreve se TODAS as linhas resultantes couberem no limite; senão deixa a linha
  intacta (ex.: string literal única muito longa → fica para o padrão heredoc/prompt).
- Só toca grupos `(...)` que abrem e fecham na MESMA linha (não mexe em expressões
  multi-linha já quebradas).
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from src.core.syntax_validator import mask_strings_and_comments

_HEREDOC_OPENER = ("<<~", "<<-", "<<'", '<<"')


def _split_ending(line: str) -> Tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n"):
        return line[:-1], "\n"
    if line.endswith("\r"):
        return line[:-1], "\r"
    return line, ""


def _find_breakable_call(masked: str) -> Optional[Tuple[int, int, List[int]]]:
    """Na linha MASCARADA, acha o grupo `(...)` balanceado na própria linha, mais à
    direita, com >= 1 vírgula de TOPO. Retorna (open_idx, close_idx, comma_idxs) ou None.

    Vírgulas dentro de `[]`/`{}` ou de grupos `()` aninhados NÃO contam (não são args
    do call escolhido). Como opera na máscara, vírgulas dentro de string também não.
    """
    stack: List[Tuple[int, List[int]]] = []
    groups: List[Tuple[int, int, List[int]]] = []
    for i, ch in enumerate(masked):
        if ch == "(":
            stack.append((i, []))
        elif ch in "[{":
            stack.append((-1, []))  # grupo não-parêntese: isola vírgulas internas
        elif ch == ")":
            if stack:
                open_i, commas = stack.pop()
                if open_i >= 0:
                    groups.append((open_i, i, commas))
        elif ch in "]}":
            if stack:
                stack.pop()
        elif ch == "," and stack:
            stack[-1][1].append(i)

    candidates = [g for g in groups if g[2]]  # só grupos com vírgula de topo
    if not candidates:
        return None
    candidates.sort(key=lambda g: g[1])  # o de fechamento mais à direita (mais externo)
    return candidates[-1]


def _wrap_one_line(line: str, masked: str, max_len: int) -> Optional[str]:
    found = _find_breakable_call(masked)
    if not found:
        return None
    open_i, close_i, commas = found

    prefix = line[: open_i + 1]      # inclui '('
    suffix = line[close_i:]          # inclui ')' e o que vier depois
    cuts = [open_i] + commas + [close_i]
    args = [line[cuts[k] + 1: cuts[k + 1]] for k in range(len(cuts) - 1)]
    if len(args) < 2:
        return None

    align = " " * (open_i + 1)       # alinhamento sob o 1º argumento (default RuboCop)
    out_lines = [f"{prefix}{args[0].strip()},"]
    for mid in args[1:-1]:
        out_lines.append(f"{align}{mid.strip()},")
    out_lines.append(f"{align}{args[-1].strip()}{suffix}")

    # Só aceita se REALMENTE resolveu (todas as linhas <= limite). Senão, não mexe:
    # ex.: um argumento string único longo demais — fica para o heredoc/prompt.
    if any(len(l) > max_len for l in out_lines):
        return None
    return "\n".join(out_lines)


_HEREDOC_OPEN_RE = re.compile(r"<<(?P<dash>[~-])?(?P<q>['\"`])?(?P<id>[A-Za-z_]\w*)")
_COMMENT_DIRECTIVE_RE = re.compile(
    r"^#\s*(?:rubocop:|frozen_string_literal:|encoding:|warn_indent:"
    r"|shareable_constant_value:|!)"
)


def _heredoc_body_lines(code: str) -> set:
    """Índices (0-based) das linhas que são CORPO de heredoc (a NÃO tocar).

    Espelha a detecção de `syntax_validator._mask_ruby_heredocs`; manter em sync.
    Necessário porque uma linha de corpo de heredoc pode começar com `#` sem ser
    comentário Ruby — quebrá-la corromperia o conteúdo.
    """
    body: set = set()
    pending: List[Tuple[str, bool]] = []
    for i, raw in enumerate(code.splitlines()):
        line, _ = _split_ending(raw)
        if pending:
            term, allow_indent = pending[0]
            is_term = (
                line.strip() == term
                if allow_indent
                else (line.rstrip() == term and not line[:1].isspace())
            )
            if is_term:
                pending.pop(0)
            else:
                body.add(i)
            continue
        scan = line.split("#", 1)[0]  # ignora comentário inline (aprox.) só na detecção
        for m in _HEREDOC_OPEN_RE.finditer(scan):
            dash, quote, ident = m.group("dash"), m.group("q"), m.group("id")
            if dash:
                pending.append((ident, True))
            elif quote or ident[:1].isupper() or ident.startswith("_"):
                pending.append((ident, False))
    return body


def _wrap_comment(line: str, max_len: int) -> Optional[str]:
    """Quebra um comentário de linha inteira em várias linhas `#`, preservando o texto.

    Retorna None se não for comentário, for diretiva/magic comment (precisa ficar em uma
    linha), ou não der para caber (ex.: uma palavra/URL única maior que o limite).
    """
    stripped = line.lstrip()
    if not stripped.startswith("#") or _COMMENT_DIRECTIVE_RE.match(stripped):
        return None
    indent = line[: len(line) - len(stripped)]
    match = re.match(r"(#+\s?)(.*)", stripped)
    if not match or not match.group(2).strip():
        return None
    prefix = indent + match.group(1)
    if len(prefix) >= max_len - 5:
        return None

    out_lines: List[str] = []
    cur = ""
    for word in match.group(2).split():
        candidate = word if not cur else f"{cur} {word}"
        if cur and len(prefix) + len(candidate) > max_len:
            out_lines.append(prefix + cur)
            cur = word
        else:
            cur = candidate
    if cur:
        out_lines.append(prefix + cur)
    if len(out_lines) <= 1 or any(len(l) > max_len for l in out_lines):
        return None
    return "\n".join(out_lines)


def wrap_long_ruby_lines(code: str, max_len: int = 80) -> Tuple[str, int]:
    """Quebra linhas Ruby que excedem `max_len` quando é seguro. Retorna
    (código, nº_de_linhas_reescritas). Nunca levanta — em dúvida, deixa intacto.

    Trata: (1) comentário de linha inteira → múltiplas linhas `#`; (2) chamada de método
    com lista de argumentos → quebra nas vírgulas de topo. NUNCA toca corpo de heredoc.
    """
    if not code or max_len <= 0:
        return code, 0
    try:
        masked_lines = mask_strings_and_comments(code, "ruby").splitlines()
    except Exception:
        return code, 0
    heredoc_lines = _heredoc_body_lines(code)

    out: List[str] = []
    wrapped = 0
    for idx, raw in enumerate(code.splitlines(keepends=True)):
        line, ending = _split_ending(raw)
        masked = masked_lines[idx] if idx < len(masked_lines) else line

        if len(line) <= max_len:
            out.append(raw)
            continue
        if idx in heredoc_lines:  # corpo de heredoc → nunca reescreve
            out.append(raw)
            continue

        stripped = line.lstrip()
        if stripped.startswith("#"):  # comentário de linha inteira
            new = _wrap_comment(line, max_len)
            if new is not None:
                out.append(new + ending)
                wrapped += 1
            else:
                out.append(raw)
            continue

        # Linha totalmente string (máscara vazia) ou que abre heredoc → não mexe.
        if not masked.strip() or any(op in line for op in _HEREDOC_OPENER):
            out.append(raw)
            continue

        new = _wrap_one_line(line, masked, max_len)
        if new is not None and new != line:
            out.append(new + ending)
            wrapped += 1
        else:
            out.append(raw)

    return "".join(out), wrapped

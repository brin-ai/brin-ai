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
- Também reescreve ternário simples usado como argumento de método (`visit a ? b : c`)
  para forma multi-linha com `if`, quando todas as linhas resultantes cabem no limite.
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
_SIMPLE_STRING_ARG_RE = re.compile(
    r"^(?P<indent>\s*)(?P<quote>['\"])(?P<body>.*)(?P=quote)(?P<comma>,?)\s*$"
)
_EXECUTE_SCRIPT_RE = re.compile(r"\bexecute_script\s*\(")
_INLINE_EXECUTE_SCRIPT_STRING_RE = re.compile(
    r"^(?P<indent>\s*)(?P<prefix>.*?\bexecute_script\s*\(\s*)"
    r"(?P<quote>['\"])(?P<body>.*)(?P=quote)(?P<suffix>\s*(?:,\s*.*)?\)\s*)$"
)
_JS_SCRIPT_MARKERS = (
    "arguments[",
    "document.",
    "window.",
    "dispatchEvent",
    "querySelector",
    "new Event(",
    ".focus()",
    ".click()",
    ".value",
)
_SIMPLE_JS_IF_ELSE_RE = re.compile(
    r"^if\s*\((?P<condition>.*?)\)\s*\{\s*(?P<body>.*?)\s*\}"
    r"\s*else\s*\{\s*(?P<else_body>.*?)\s*\}\s*;?$"
)
_SIMPLE_JS_IF_RE = re.compile(
    r"^if\s*\((?P<condition>.*?)\)\s*\{\s*(?P<body>.*?)\s*\}\s*;?$"
)
_COMMAND_WITH_ARG_RE = re.compile(
    r"^(?P<indent>\s*)(?P<call>[A-Za-z_]\w*[!?]?(?:\.[A-Za-z_]\w*[!?]?)*)\s+(?P<arg>.+)$"
)
_RUBY_KEYWORDS_NOT_COMMANDS = {
    "alias",
    "and",
    "begin",
    "break",
    "case",
    "class",
    "def",
    "defined?",
    "do",
    "else",
    "elsif",
    "end",
    "ensure",
    "false",
    "for",
    "if",
    "in",
    "module",
    "next",
    "nil",
    "not",
    "or",
    "redo",
    "rescue",
    "retry",
    "return",
    "self",
    "super",
    "then",
    "true",
    "undef",
    "unless",
    "until",
    "when",
    "while",
    "yield",
}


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


def _paren_delta(masked: str) -> int:
    return masked.count("(") - masked.count(")")


def _advance_execute_script_depth(masked: str, current_depth: int) -> int:
    if current_depth > 0:
        return max(0, current_depth + _paren_delta(masked))
    match = _EXECUTE_SCRIPT_RE.search(masked)
    if not match:
        return 0
    return max(0, _paren_delta(masked[match.start():]))


def _looks_like_javascript_script(body: str) -> bool:
    return any(marker in body for marker in _JS_SCRIPT_MARKERS)


def _split_javascript_statements(body: str) -> List[str]:
    statements: List[str] = []
    cur: List[str] = []
    quote: Optional[str] = None
    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0

    for ch in body.strip():
        cur.append(ch)
        if quote:
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"', "`"):
            quote = ch
        elif ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth:
            paren_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth:
            bracket_depth -= 1
        elif ch == "{":
            brace_depth += 1
        elif ch == "}" and brace_depth:
            brace_depth -= 1
        elif ch == ";" and not (paren_depth or bracket_depth or brace_depth):
            statement = "".join(cur).strip()
            if statement:
                statements.append(statement)
            cur = []

    tail = "".join(cur).strip()
    if tail:
        statements.append(tail)
    return statements


def _split_js_inner_statements(body: str) -> List[str]:
    return _split_javascript_statements(body)


def _expand_simple_js_if(statement: str) -> Optional[List[str]]:
    match = _SIMPLE_JS_IF_ELSE_RE.match(statement)
    if match:
        condition = match.group("condition").strip()
        body = _split_js_inner_statements(match.group("body").strip())
        else_body = _split_js_inner_statements(match.group("else_body").strip())
        if not condition or not body or not else_body:
            return None
        return [
            f"if ({condition}) {{",
            *(f"  {line}" for line in body),
            "} else {",
            *(f"  {line}" for line in else_body),
            "}",
        ]

    match = _SIMPLE_JS_IF_RE.match(statement)
    if not match:
        return None
    condition = match.group("condition").strip()
    body = _split_js_inner_statements(match.group("body").strip())
    if not condition or not body:
        return None
    return [
        f"if ({condition}) {{",
        *(f"  {line}" for line in body),
        "}",
    ]


def _javascript_heredoc_lines(body: str, max_body_width: int) -> Optional[List[str]]:
    out_lines: List[str] = []
    for statement in _split_javascript_statements(body):
        if len(statement) <= max_body_width:
            out_lines.append(statement)
            continue
        expanded = _expand_simple_js_if(statement)
        if expanded is None or any(len(line) > max_body_width for line in expanded):
            return None
        out_lines.extend(expanded)
    return out_lines


def _wrap_execute_script_string_arg(
    line: str,
    max_len: int,
    *,
    inside_execute_script: bool,
) -> Optional[str]:
    """Converte string JS longa em heredoc quando ela é argumento de execute_script.

    O caso comum gerado pelo LLM é:
        'arguments[0]....; arguments[0]....;',

    Em Ruby, isso fica bem e lint-clean como:
        <<~'JS',
          arguments[0]....;
          arguments[0]....;
        JS
    """
    if not inside_execute_script:
        return None
    match = _SIMPLE_STRING_ARG_RE.match(line)
    if not match:
        return None

    indent = match.group("indent")
    quote = match.group("quote")
    body = match.group("body").strip()
    comma = match.group("comma")
    if not body or quote in body or "\\" in body:
        return None
    if not _looks_like_javascript_script(body):
        return None

    body_indent = indent + "  "
    statements = _javascript_heredoc_lines(body, max_len - len(body_indent))
    if not statements:
        return None

    heredoc_marker = "<<~JS" if "#{" in body else "<<~'JS'"
    opener = f"{indent}{heredoc_marker}{comma}"
    closer = f"{indent}JS"
    out_lines = [opener, *(f"{body_indent}{stmt}" for stmt in statements), closer]
    if any(len(out_line) > max_len for out_line in out_lines):
        return None
    return "\n".join(out_lines)


def _wrap_inline_execute_script_string(line: str, max_len: int) -> Optional[str]:
    match = _INLINE_EXECUTE_SCRIPT_STRING_RE.match(line)
    if not match:
        return None

    indent = match.group("indent")
    prefix = match.group("prefix")
    quote = match.group("quote")
    body = match.group("body").strip()
    suffix = match.group("suffix")
    if not body or quote in body or "\\" in body:
        return None
    if not _looks_like_javascript_script(body):
        return None

    body_indent = indent + "  "
    statements = _javascript_heredoc_lines(body, max_len - len(body_indent))
    if not statements:
        return None

    heredoc_marker = "<<~JS" if "#{" in body else "<<~'JS'"
    opener = f"{indent}{prefix}{heredoc_marker}{suffix}"
    closer = f"{indent}JS"
    out_lines = [opener, *(f"{body_indent}{stmt}" for stmt in statements), closer]
    if any(len(out_line) > max_len for out_line in out_lines):
        return None
    return "\n".join(out_lines)


def _find_top_level_spaced_char(masked: str, needle: str, start: int = 0) -> int:
    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0
    for idx in range(start, len(masked)):
        ch = masked[idx]
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth:
            paren_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth:
            bracket_depth -= 1
        elif ch == "{":
            brace_depth += 1
        elif ch == "}" and brace_depth:
            brace_depth -= 1
        if ch != needle or paren_depth or bracket_depth or brace_depth:
            continue
        before = masked[idx - 1] if idx > 0 else ""
        after = masked[idx + 1] if idx + 1 < len(masked) else ""
        if before.isspace() and after.isspace():
            return idx
    return -1


def _split_top_level_ternary(arg: str, masked_arg: str) -> Optional[Tuple[str, str, str]]:
    question_idx = _find_top_level_spaced_char(masked_arg, "?")
    if question_idx < 0:
        return None
    colon_idx = _find_top_level_spaced_char(masked_arg, ":", start=question_idx + 1)
    if colon_idx < 0:
        return None

    condition = arg[:question_idx].strip()
    true_expr = arg[question_idx + 1:colon_idx].strip()
    false_expr = arg[colon_idx + 1:].strip()
    if not condition or not true_expr or not false_expr:
        return None
    return condition, true_expr, false_expr


def _wrap_command_ternary_arg(line: str, masked: str, max_len: int) -> Optional[str]:
    match = _COMMAND_WITH_ARG_RE.match(line)
    masked_match = _COMMAND_WITH_ARG_RE.match(masked)
    if not match or not masked_match:
        return None
    call = match.group("call")
    if call in _RUBY_KEYWORDS_NOT_COMMANDS or "." in call:
        return None

    arg = match.group("arg")
    masked_arg = masked_match.group("arg")
    split = _split_top_level_ternary(arg, masked_arg)
    if split is None:
        return None

    condition, true_expr, false_expr = split
    indent = match.group("indent")
    body_indent = indent + "  "
    branch_indent = indent + "    "
    out_lines = [
        f"{indent}{call}(",
        f"{body_indent}if {condition}",
        f"{branch_indent}{true_expr}",
        f"{body_indent}else",
        f"{branch_indent}{false_expr}",
        f"{body_indent}end",
        f"{indent})",
    ]
    if any(len(out_line) > max_len for out_line in out_lines):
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
    execute_script_depth = 0
    for idx, raw in enumerate(code.splitlines(keepends=True)):
        line, ending = _split_ending(raw)
        masked = masked_lines[idx] if idx < len(masked_lines) else line

        if len(line) <= max_len:
            out.append(raw)
            execute_script_depth = _advance_execute_script_depth(masked, execute_script_depth)
            continue
        if idx in heredoc_lines:  # corpo de heredoc → nunca reescreve
            out.append(raw)
            execute_script_depth = _advance_execute_script_depth(masked, execute_script_depth)
            continue

        stripped = line.lstrip()
        if stripped.startswith("#"):  # comentário de linha inteira
            new = _wrap_comment(line, max_len)
            if new is not None:
                out.append(new + ending)
                wrapped += 1
            else:
                out.append(raw)
            execute_script_depth = _advance_execute_script_depth(masked, execute_script_depth)
            continue

        script_arg = _wrap_execute_script_string_arg(
            line,
            max_len,
            inside_execute_script=execute_script_depth > 0,
        )
        if script_arg is not None:
            out.append(script_arg + ending)
            wrapped += 1
            execute_script_depth = _advance_execute_script_depth(masked, execute_script_depth)
            continue

        # Linha totalmente string (máscara vazia) ou que abre heredoc → não mexe.
        if not masked.strip() or any(op in line for op in _HEREDOC_OPENER):
            out.append(raw)
            execute_script_depth = _advance_execute_script_depth(masked, execute_script_depth)
            continue

        inline_script = _wrap_inline_execute_script_string(line, max_len)
        if inline_script is not None:
            out.append(inline_script + ending)
            wrapped += 1
            execute_script_depth = _advance_execute_script_depth(masked, execute_script_depth)
            continue

        ternary_arg = _wrap_command_ternary_arg(line, masked, max_len)
        if ternary_arg is not None:
            out.append(ternary_arg + ending)
            wrapped += 1
            execute_script_depth = _advance_execute_script_depth(masked, execute_script_depth)
            continue

        new = _wrap_one_line(line, masked, max_len)
        if new is not None and new != line:
            out.append(new + ending)
            wrapped += 1
        else:
            out.append(raw)

        execute_script_depth = _advance_execute_script_depth(masked, execute_script_depth)

    return "".join(out), wrapped

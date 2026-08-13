"""
SyntaxValidator — Validação sintática básica antes de executar código.
SyntaxFixer — Correção automática de erros de sintaxe simples.

Detecta erros óbvios que podem ser corrigidos sem executar Docker:
- Parênteses/chaves/colchetes não balanceados
- Strings não fechadas
- Ponto-vírgula ausente em Java (heurística)

O SyntaxFixer tenta corrigir automaticamente erros óbvios ANTES de 
desperdiçar uma tentativa, economizando tempo e custos.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple


class ValidationSeverity(Enum):
    """Severidade da validação."""
    ERROR = "error"       # Erro fatal, não executar
    WARNING = "warning"   # Suspeito, mas pode funcionar
    INFO = "info"         # Informação apenas


@dataclass
class ValidationIssue:
    """Representa um problema de validação."""
    severity: ValidationSeverity
    message: str
    line: Optional[int] = None
    column: Optional[int] = None
    suggestion: Optional[str] = None

    def __str__(self) -> str:
        location = ""
        if self.line is not None:
            location = f" (line {self.line}"
            if self.column is not None:
                location += f", column {self.column}"
            location += ")"
        
        severity_icon = {
            ValidationSeverity.ERROR: "❌",
            ValidationSeverity.WARNING: "⚠️",
            ValidationSeverity.INFO: "ℹ️",
        }
        
        msg = f"{severity_icon[self.severity]} {self.message}{location}"
        if self.suggestion:
            msg += f"\n   💡 {self.suggestion}"
        return msg


class SyntaxValidator:
    """Validador sintático universal para múltiplas linguagens."""

    def validate(self, code: str, language: str = "auto") -> List[ValidationIssue]:
        """
        Valida código e retorna lista de issues.
        
        Args:
            code: Código-fonte a validar
            language: 'typescript', 'javascript', 'java', 'ruby', 'auto'
        
        Returns:
            Lista de ValidationIssue (vazia se tudo OK)
        """
        if language == "auto":
            language = self._detect_language(code)
        
        issues: List[ValidationIssue] = []
        
        # Validações universais (todas as linguagens)
        issues.extend(self._check_balanced_brackets(code, language))
        issues.extend(self._check_unclosed_strings(code, language))
        issues.extend(self._check_truncated_or_incomplete_lines(code, language))
        issues.extend(self._check_broken_imports(code, language))
        
        # Validações específicas por linguagem
        if language in ("typescript", "javascript"):
            issues.extend(self._check_javascript(code))
        elif language == "java":
            issues.extend(self._check_java(code))
        elif language == "ruby":
            issues.extend(self._check_ruby(code))

        return issues

    def _check_truncated_or_incomplete_lines(self, code: str, language: str) -> List[ValidationIssue]:
        """Detecta linhas truncadas/incompletas comuns em saídas de LLM."""
        issues: List[ValidationIssue] = []
        lines = code.split("\n")
        for i, raw_line in enumerate(lines, 1):
            line = raw_line.rstrip()
            if not line.strip():
                continue
            if re.match(r"^\s*(//|#|/\*|\*|\*/)", line):
                continue

            # Sinais clássicos de truncamento
            stripped = line.strip()
            if stripped.endswith(("...", "..")):
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message="Line appears truncated/incomplete",
                    line=i,
                    suggestion="Complete the expression or remove the truncated fragment",
                ))
                continue

            if stripped.endswith(("=>", "=", "+", "-", "*", "/", ",")):
                next_significant = self._next_significant_line(lines, i)
                if next_significant is None:
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message="Line appears truncated/incomplete",
                        line=i,
                        suggestion="Complete the expression or remove the truncated fragment",
                    ))

            # Declarações abertas sem fechamento esperado
            if language in ("typescript", "javascript", "nodejs"):
                if re.match(r"^\s*(import|export)\b", line) and "from" in line and not line.strip().endswith((";", "'","\"")):
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message="Import/export may be truncated",
                        line=i,
                        suggestion="Finish the import with a module and ';'",
                    ))

            if language == "ruby":
                if re.match(r"^\s*require\s+['\"][^'\"]*$", line):
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message="Ruby require has an unclosed string",
                        line=i,
                        suggestion="Close the require quote",
                    ))

            if language == "java":
                if re.match(r"^\s*import\s+[\w\.\*]+\s*$", line) and not line.strip().endswith(";"):
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message="Java import is missing the final ';'",
                        line=i,
                        suggestion="Finish the import with ';'",
                    ))

        return issues

    def _next_significant_line(self, lines: List[str], current_line: int) -> Optional[str]:
        """Retorna a próxima linha útil após `current_line` (1-indexed)."""
        for raw_line in lines[current_line:]:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if re.match(r"^(//|#|/\*|\*|\*/)", stripped):
                continue
            return raw_line
        return None

    def _check_broken_imports(self, code: str, language: str) -> List[ValidationIssue]:
        """Valida imports quebrados que passam em checks simples de brackets."""
        issues: List[ValidationIssue] = []
        lines = code.split("\n")

        if language in ("typescript", "javascript", "nodejs"):
            for i, line in enumerate(lines, 1):
                stripped = line.strip()
                if not stripped.startswith(("import ", "const ", "let ", "var ")):
                    continue
                if "require(" in stripped and not re.search(r"require\(['\"][^'\"]+['\"]\)", stripped):
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message="Broken/incomplete require",
                        line=i,
                        suggestion="Use a complete require('module') call",
                    ))
                if stripped.startswith("import ") and " from " in stripped and not re.search(r"from\s+['\"][^'\"]+['\"]", stripped):
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message="ESM import has no valid module",
                        line=i,
                        suggestion="Use from 'module'",
                    ))

        if language == "ruby":
            for i, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("require ") and not re.search(r"require\s+['\"][^'\"]+['\"]", stripped):
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message="Invalid Ruby require",
                        line=i,
                        suggestion="Use require 'module'",
                    ))

        if language == "java":
            for i, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("import ") and (";" not in stripped or stripped.endswith(".")):
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message="Broken Java import",
                        line=i,
                        suggestion="Use import with a complete package and ';'",
                    ))

        return issues

    def _detect_language(self, code: str) -> str:
        """Detecta linguagem por heurística."""
        # TypeScript
        if "import" in code and ("from " in code or "= require(" in code):
            if ": " in code[:500] or "interface" in code or "<" in code:
                return "typescript"
            return "javascript"
        
        # Java
        if "public class" in code or "package " in code or "@" in code[:200]:
            return "java"
        
        # Ruby
        if "require " in code or "do" in code or "end" in code:
            return "ruby"
        
        return "unknown"

    def _check_balanced_brackets(self, code: str, language: str = "auto") -> List[ValidationIssue]:
        """Verifica se parênteses/chaves/colchetes estão balanceados."""
        issues = []
        stack = []
        pairs = {"(": ")", "[": "]", "{": "}"}
        reverse_pairs = {v: k for k, v in pairs.items()}
        
        # Mascara strings/comentários/regex preservando offsets para manter linhas corretas.
        cleaned = self._remove_strings_and_comments(code, language=language)
        
        for i, char in enumerate(cleaned):
            if char in pairs:
                stack.append((char, i))
            elif char in reverse_pairs:
                if not stack:
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message=f"'{char}' has no matching opener",
                        line=self._get_line_number(code, i),
                        column=self._get_column_number(code, i),
                        suggestion=f"Remove '{char}' or add '{reverse_pairs[char]}' before this position"
                    ))
                else:
                    opener, pos = stack.pop()
                    expected_closer = pairs[opener]
                    if char != expected_closer:
                        issues.append(ValidationIssue(
                            severity=ValidationSeverity.ERROR,
                            message=f"'{opener}' opened on line {self._get_line_number(code, pos)} "
                                    f"but closed with '{char}' instead of '{expected_closer}'",
                            line=self._get_line_number(code, i),
                            column=self._get_column_number(code, i),
                            suggestion=f"Use '{expected_closer}' to close it"
                        ))
        
        # Verificar se sobrou algo aberto
        for opener, pos in stack:
            issues.append(ValidationIssue(
                severity=ValidationSeverity.ERROR,
                message=f"'{opener}' was not closed",
                line=self._get_line_number(code, pos),
                column=self._get_column_number(code, pos),
                suggestion=f"Add '{pairs[opener]}' at the end"
            ))
        
        return issues

    def _check_unclosed_strings(self, code: str, language: str = "auto") -> List[ValidationIssue]:
        """Verifica strings não fechadas."""
        issues = []

        lines = self._mask_regex_literals(code, language).split('\n')
        for line_num, line in enumerate(lines, 1):
            code_only = self._strip_inline_comment_preserving_strings(line)
            unclosed_quote = self._find_unclosed_quote(code_only)
            if unclosed_quote:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"String with {unclosed_quote} was not closed",
                    line=line_num,
                    suggestion=f"Add {unclosed_quote} at the end of the string"
                ))

        return issues

    def _strip_inline_comment_preserving_strings(self, line: str) -> str:
        """Remove comentário inline sem quebrar URLs/strings."""
        comment_start = self._find_inline_comment_start(line)
        if comment_start is not None:
            return line[:comment_start]
        return line

    def _find_inline_comment_start(self, line: str) -> Optional[int]:
        """Retorna o índice de comentário inline fora de strings."""
        in_single = False
        in_double = False
        in_backtick = False
        escaped = False

        for i, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and (in_single or in_double or in_backtick):
                escaped = True
                continue
            if ch == "'" and not in_double and not in_backtick:
                in_single = not in_single
                continue
            if ch == '"' and not in_single and not in_backtick:
                in_double = not in_double
                continue
            if ch == "`" and not in_single and not in_double:
                in_backtick = not in_backtick
                continue
            if in_single or in_double or in_backtick:
                continue
            if line.startswith("//", i):
                return i
            if ch == "#" and (i == 0 or line[i - 1].isspace()):
                return i
        return None

    def _mask_inline_comments_preserving_strings(self, text: str) -> str:
        masked_lines: List[str] = []
        for line in text.splitlines(keepends=True):
            newline = ""
            body = line
            if line.endswith("\r\n"):
                body = line[:-2]
                newline = "\r\n"
            elif line.endswith("\n"):
                body = line[:-1]
                newline = "\n"
            comment_start = self._find_inline_comment_start(body)
            if comment_start is None:
                masked_lines.append(line)
                continue
            masked_lines.append(
                body[:comment_start]
                + self._preserve_layout_mask(body[comment_start:])
                + newline
            )
        return "".join(masked_lines)

    def _find_unclosed_quote(self, line: str) -> Optional[str]:
        """Retorna quote não fechado em uma linha, se houver."""
        in_single = False
        in_double = False
        escaped = False

        for ch in line:
            if escaped:
                escaped = False
                continue
            if ch == "\\" and (in_single or in_double):
                escaped = True
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
                continue
            if ch == '"' and not in_single:
                in_double = not in_double
                continue

        if in_single:
            return "'"
        if in_double:
            return '"'
        return None

    def _check_javascript(self, code: str) -> List[ValidationIssue]:
        """Validações específicas para JavaScript/TypeScript."""
        issues = []
        
        # Check: async sem await (warning)
        if "async " in code and "await " not in code:
            issues.append(ValidationIssue(
                severity=ValidationSeverity.WARNING,
                message="'async' function declared but does not use 'await'",
                suggestion="Remove 'async' if 'await' is not used"
            ))
        
        # Check: import com vírgula no final (erro comum)
        if re.search(r'import\s+.*,\s*from', code):
            issues.append(ValidationIssue(
                severity=ValidationSeverity.WARNING,
                message="Import may have an incorrect comma",
                suggestion="Check import syntax"
            ))

        issues.extend(self._check_javascript_step_signatures(code))

        return issues

    def _check_javascript_step_signatures(self, code: str) -> List[ValidationIssue]:
        """Valida regex em step definitions JS/TS para evitar falso positivo de brackets."""
        issues: List[ValidationIssue] = []

        for line_num, line in enumerate(code.splitlines(), 1):
            stripped = line.strip()
            if not re.match(r"^(Given|When|Then|And|But)\s*\(", stripped):
                continue

            literal = self._extract_javascript_step_regex_literal(line)
            if literal:
                _, _, pattern, _flags = literal
                try:
                    re.compile(pattern)
                except re.error as exc:
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message=f"Invalid JS/TS step regex: {exc.msg}",
                        line=line_num,
                        suggestion="Balance groups/characters inside `/.../` in the step definition",
                    ))
                continue

            if re.match(r"^(Given|When|Then|And|But)\s*\(\s*/", stripped):
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message="JS/TS step signature has an incomplete regex",
                    line=line_num,
                    suggestion="Use a complete regex in the format `Given(/^...$/, async function () {`",
                ))

        return issues

    def _check_java(self, code: str) -> List[ValidationIssue]:
        """Validações específicas para Java."""
        issues = []
        
        # Check: métodos sem ';' (heurística simples)
        lines = code.split('\n')
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            # Linha de código que não é declaração/controle e não termina com ; ou {
            if (stripped and 
                not stripped.startswith("//") and 
                not stripped.startswith("@") and
                not stripped.startswith("import") and
                not stripped.startswith("package") and
                not any(stripped.startswith(kw) for kw in ["public", "private", "protected", "class", "interface"]) and
                not stripped.endswith((";", "{", "}", "(", ")"))):
                
                if len(stripped) > 10:  # Linha substancial
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.WARNING,
                        message="Line may be missing ';'",
                        line=i,
                        suggestion="Check that the statement ends with ';'"
                    ))
        
        return issues

    def _check_ruby(self, code: str) -> List[ValidationIssue]:
        """Validações específicas para Ruby."""
        issues = []

        # Check: blocos Ruby sem 'end' correspondente.
        # Contamos apenas keywords em posição de abertura de bloco para
        # evitar falsos positivos com modificadores inline como:
        #   raise 'x' unless condition
        do_count = self._count_ruby_do_blocks(code)
        control_count = self._count_ruby_keyword_blocks(code)
        end_count = len(re.findall(r'\bend\b', code))
        expected_ends = do_count + control_count
        
        if end_count < expected_ends:
            issues.append(ValidationIssue(
                severity=ValidationSeverity.WARNING,
                message=f"Missing {expected_ends - end_count} 'end' in the code",
                suggestion="Each 'do', 'if', 'def', etc. needs an 'end'"
            ))
        elif end_count > expected_ends:
            issues.append(ValidationIssue(
                severity=ValidationSeverity.WARNING,
                message=f"{end_count - expected_ends} extra 'end' detected",
                suggestion="Remove unnecessary 'end' tokens"
            ))

        issues.extend(self._check_ruby_step_signatures(code))
        
        return issues

    def _count_ruby_do_blocks(self, code: str) -> int:
        """Conta ocorrências de `do` que realmente abrem bloco."""
        count = 0
        for raw_line in code.splitlines():
            line = self._strip_inline_comment_preserving_strings(raw_line).strip()
            if not line:
                continue
            count += len(re.findall(r'\bdo\b', line))
        return count

    def _count_ruby_keyword_blocks(self, code: str) -> int:
        """Conta keywords Ruby que abrem bloco e precisam de `end`."""
        block_openers = re.compile(r'^\s*(if|unless|while|case|class|module|def|begin)\b')
        count = 0
        for raw_line in code.splitlines():
            line = self._strip_inline_comment_preserving_strings(raw_line)
            if block_openers.match(line):
                count += 1
        return count

    def _check_ruby_step_signatures(self, code: str) -> List[ValidationIssue]:
        """Valida assinaturas de step definitions Ruby que costumam falhar por regex malformada."""
        issues: List[ValidationIssue] = []
        regex_step_re = re.compile(
            r"^\s*(Given|When|Then|And|But)\s*\(?\s*/(?P<pattern>.*)/\s*\)?\s*do\b"
        )

        for line_num, line in enumerate(code.splitlines(), 1):
            stripped = line.strip()
            if not re.match(r"^(Given|When|Then|And|But)\b", stripped):
                if re.match(r"^end\s*[\)\]\}]+\s*$", stripped):
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message="Ruby `end` followed immediately by an extra closing delimiter",
                        line=line_num,
                        suggestion="Remove extra delimiters after `end`",
                    ))
                continue

            regex_match = regex_step_re.match(stripped)
            if regex_match:
                pattern = regex_match.group("pattern")
                try:
                    re.compile(pattern)
                except re.error as exc:
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message=f"Invalid Ruby step regex: {exc.msg}",
                        line=line_num,
                        suggestion="Balance groups/characters inside `/.../` before `do`",
                    ))
                continue

            if re.match(r"^(Given|When|Then|And|But)\s*\(?\s*/", stripped) and " do" in stripped:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message="Ruby step signature has an incomplete regex",
                    line=line_num,
                    suggestion="Use a complete regex in the format `Given(/^...$/) do`",
                ))
                continue

            if " do" in stripped:
                signature_prefix = re.sub(r"\s+do\b.*$", "", stripped)
                unclosed_quote = self._find_unclosed_quote(signature_prefix)
                if unclosed_quote:
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        message=f"Ruby step signature with {unclosed_quote} was not closed",
                        line=line_num,
                        suggestion="Close the step expression quote before `do`",
                    ))

        return issues

    @staticmethod
    def _preserve_layout_mask(text: str) -> str:
        return "".join("\n" if ch == "\n" else " " for ch in text)

    def _mask_ruby_step_regex_literals(self, code: str) -> str:
        step_regex_re = re.compile(
            r"^(\s*(?:Given|When|Then|And|But)\s*\(?\s*)/(.*)/(\s*\)?\s*do\b.*)$",
            re.MULTILINE,
        )
        return step_regex_re.sub(
            lambda match: (
                match.group(1)
                + self._preserve_layout_mask("/" + match.group(2) + "/")
                + match.group(3)
            ),
            code,
        )

    # Abertura de heredoc: `<<`, opcional `~`/`-` (squiggly/dash), aspa opcional, identificador.
    _RUBY_HEREDOC_OPENER_RE = re.compile(
        r"<<(?P<dash>[~-])?(?P<quote>['\"`])?(?P<id>[A-Za-z_]\w*)(?P<quote2>['\"`])?"
    )

    @staticmethod
    def _split_line_ending(line: str) -> Tuple[str, str]:
        if line.endswith("\r\n"):
            return line[:-2], "\r\n"
        if line.endswith("\n"):
            return line[:-1], "\n"
        if line.endswith("\r"):
            return line[:-1], "\r"
        return line, ""

    def _mask_ruby_heredocs(self, code: str) -> str:
        """Mascara o CORPO de heredocs Ruby (`<<~JS ... JS`), preservando offsets/linhas.

        O corpo de um heredoc é string literal: JavaScript passado a
        `page.execute_script(<<~JS ... JS)` (idiomático com Capybara/Selenium) NÃO é
        contaminação de linguagem. Sem isso, `const`/`let`/`=> {` dentro do heredoc
        vazavam para as heurísticas de "linguagem errada" como falso positivo
        BLOQUEANTE. A linha de abertura e a do terminador permanecem intactas (são
        código real); só as linhas internas viram espaços.
        """
        lines = code.splitlines(keepends=True)
        out: List[str] = []
        pending: List[Tuple[str, bool]] = []  # (terminador, permite_indentacao)

        for raw in lines:
            body, ending = self._split_line_ending(raw)

            if pending:
                terminator, allow_indent = pending[0]
                if allow_indent:
                    is_terminator = body.strip() == terminator
                else:
                    is_terminator = body.rstrip() == terminator and not body[:1].isspace()
                if is_terminator:
                    out.append(raw)  # terminador: código real, mantém
                    pending.pop(0)
                else:
                    out.append(self._preserve_layout_mask(body) + ending)  # corpo: mascara
                continue

            # Fora de heredoc: procura aberturas só em código real (ignora comentário inline).
            comment_start = self._find_inline_comment_start(body)
            scan_region = body if comment_start is None else body[:comment_start]
            for match in self._RUBY_HEREDOC_OPENER_RE.finditer(scan_region):
                dash = match.group("dash")
                quote = match.group("quote")
                identifier = match.group("id")
                if dash:
                    allow_indent = True   # <<~ / <<- : terminador pode ser indentado
                elif quote:
                    allow_indent = False  # <<"EOF" / <<'EOF'
                elif identifier[:1].isupper() or identifier.startswith("_"):
                    allow_indent = False  # <<EOF : tag convencional em CAIXA ALTA
                else:
                    continue              # `arr <<var` = left-shift, não heredoc
                # Formas "bare" (sem ~/-) não podem seguir um operando (seria left-shift).
                if not dash:
                    prev = scan_region[match.start() - 1] if match.start() > 0 else ""
                    if prev and (prev.isalnum() or prev in "_)]}\"'`"):
                        continue
                pending.append((identifier, allow_indent))
            out.append(raw)

        return "".join(out)

    def _extract_javascript_step_regex_literal(
        self,
        line: str,
    ) -> Optional[Tuple[int, int, str, str]]:
        """Extrai `/.../flags` de steps JS/TS preservando char classes e escapes."""
        if not re.match(r"^\s*(Given|When|Then|And|But)\s*\(", line):
            return None

        open_paren = line.find("(")
        if open_paren < 0:
            return None

        cursor = open_paren + 1
        while cursor < len(line) and line[cursor].isspace():
            cursor += 1
        if cursor >= len(line) or line[cursor] != "/":
            return None

        start = cursor
        cursor += 1
        escaped = False
        in_char_class = False

        while cursor < len(line):
            char = line[cursor]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == "[" and not in_char_class:
                in_char_class = True
            elif char == "]" and in_char_class:
                in_char_class = False
            elif char == "/" and not in_char_class:
                end = cursor
                cursor += 1
                while cursor < len(line) and line[cursor].isalpha():
                    cursor += 1
                return (start, cursor, line[start + 1:end], line[end + 1:cursor])
            cursor += 1

        return None

    def _mask_javascript_step_regex_literals(self, code: str) -> str:
        masked_lines: List[str] = []
        for line in code.splitlines(keepends=True):
            literal = self._extract_javascript_step_regex_literal(line)
            if not literal:
                masked_lines.append(line)
                continue

            start, end, _pattern, _flags = literal
            masked_lines.append(
                line[:start] + self._preserve_layout_mask(line[start:end]) + line[end:]
            )
        return "".join(masked_lines)

    def _mask_regex_literals(self, code: str, language: str) -> str:
        if language not in ("typescript", "javascript", "nodejs", "ruby"):
            return code

        regex_literal_re = re.compile(
            r"/(?:(?:\\.|[^/\\\n\[]|\[(?:\\.|[^\]\\\n])*\])+)/(?:[a-zA-Z]*)"
        )
        return regex_literal_re.sub(
            lambda match: self._preserve_layout_mask(match.group(0)),
            code,
        )

    def _remove_strings_and_comments(self, code: str, language: str = "auto") -> str:
        """Mascara strings, comentários e regex sem perder offsets/linhas."""
        masked = code

        if language == "ruby":
            masked = self._mask_ruby_heredocs(masked)
            masked = self._mask_ruby_step_regex_literals(masked)
        elif language in ("typescript", "javascript", "nodejs"):
            masked = self._mask_javascript_step_regex_literals(masked)

        # Comentários em bloco primeiro, para não conflitar com comentários inline.
        masked = re.sub(
            r"/\*.*?\*/",
            lambda match: self._preserve_layout_mask(match.group(0)),
            masked,
            flags=re.DOTALL,
        )
        masked = self._mask_inline_comments_preserving_strings(masked)

        # Strings
        masked = re.sub(
            r'"(?:\\.|[^"\\])*"',
            lambda match: self._preserve_layout_mask(match.group(0)),
            masked,
        )
        masked = re.sub(
            r"'(?:\\.|[^'\\])*'",
            lambda match: self._preserve_layout_mask(match.group(0)),
            masked,
        )
        masked = re.sub(
            r"`(?:\\.|[^`\\])*`",
            lambda match: self._preserve_layout_mask(match.group(0)),
            masked,
            flags=re.DOTALL,
        )

        # Regex literals comuns em JS/TS/Ruby step definitions.
        masked = self._mask_regex_literals(masked, language)

        return masked

    def _get_line_number(self, code: str, position: int) -> int:
        """Converte posição de caractere em número de linha."""
        return code[:position].count('\n') + 1

    def _get_column_number(self, code: str, position: int) -> int:
        """Converte posição de caractere em número de coluna (base 1)."""
        line_start = code.rfind('\n', 0, position)
        if line_start == -1:
            return position + 1
        return position - line_start


def validate_code(code: str, language: str = "auto") -> tuple[bool, List[ValidationIssue]]:
    """
    Função helper para validação rápida.

    Returns:
        (is_valid, issues) — is_valid é False se há erros (severidade ERROR)
    """
    validator = SyntaxValidator()
    issues = validator.validate(code, language)

    has_errors = any(issue.severity == ValidationSeverity.ERROR for issue in issues)
    return (not has_errors, issues)


def mask_strings_and_comments(code: str, language: str = "auto") -> str:
    """Mascara strings/comentários preservando offsets e número de linhas.

    Útil para heurísticas que só devem inspecionar CÓDIGO real (ex.: detecção de
    linguagem errada) e não devem casar com conteúdo dentro de string literal — por
    exemplo, JavaScript embutido num `page.execute_script("const x = ...")` de Ruby.
    """
    return SyntaxValidator()._remove_strings_and_comments(code, language=language)


if __name__ == "__main__":
    # Testes rápidos
    test_cases = [
        ("const x = (1 + 2;", "javascript", False),
        ("const x = '123;", "javascript", False),
        ("async function test() { return 1; }", "javascript", False),  # warning, não error
        ("public void test() {", "java", False),
        ("if condition\n  puts 'ok'", "ruby", False),
    ]


class SyntaxFixer:
    """
    Corretor automático de erros de sintaxe simples.
    
    Tenta corrigir erros óbvios antes de desperdiçar uma tentativa:
    - Adiciona parênteses/chaves/colchetes faltando
    - Fecha strings não fechadas
    - Corrige indentação básica
    
    Retorna (código_corrigido, foi_corrigido, descrição_das_correções)
    """
    
    def fix(self, code: str, issues: List[ValidationIssue], language: str = "auto") -> Tuple[str, bool, List[str]]:
        """
        Tenta corrigir automaticamente os issues detectados.
        
        Args:
            code: Código original
            issues: Lista de ValidationIssue do SyntaxValidator
            language: Linguagem do código
        
        Returns:
            (código_corrigido, foi_modificado, lista_de_correções)
        """
        if not issues:
            return (code, False, [])
        
        # Filtrar apenas erros que podemos corrigir automaticamente
        fixable_errors = [i for i in issues if i.severity == ValidationSeverity.ERROR]
        
        if not fixable_errors:
            return (code, False, [])
        
        fixed_code = code
        corrections_made = []
        
        # 1. Remover fechamentos soltos óbvios, ex.: Ruby `end)`
        fixed_code, unmatched_closer_fixes = self._fix_unmatched_closing_brackets(fixed_code, fixable_errors)
        corrections_made.extend(unmatched_closer_fixes)

        # 2. Corrigir fechamento final ausente em step definitions JS/TS.
        if language in ("typescript", "javascript", "nodejs", "auto"):
            fixed_code, step_closure_fixes = self._fix_trailing_javascript_step_closure(
                fixed_code,
                fixable_errors,
            )
            corrections_made.extend(step_closure_fixes)
            if step_closure_fixes:
                fixable_errors = [
                    issue for issue in SyntaxValidator().validate(fixed_code, language)
                    if issue.severity == ValidationSeverity.ERROR
                ]

        # 3. Corrigir parênteses/chaves/colchetes não fechados
        fixed_code, bracket_fixes = self._fix_unclosed_brackets(fixed_code, fixable_errors)
        corrections_made.extend(bracket_fixes)
        
        # 4. Corrigir strings não fechadas
        fixed_code, string_fixes = self._fix_unclosed_strings(fixed_code, fixable_errors)
        corrections_made.extend(string_fixes)
        
        # 5. Adicionar 'end' faltando (Ruby)
        if language in ("ruby", "auto"):
            fixed_code, end_fixes = self._fix_missing_ends(fixed_code, fixable_errors)
            corrections_made.extend(end_fixes)
        
        was_modified = len(corrections_made) > 0
        return (fixed_code, was_modified, corrections_made)

    def _fix_unmatched_closing_brackets(self, code: str, issues: List[ValidationIssue]) -> Tuple[str, List[str]]:
        """Remove closers sem abertura correspondente quando a posição é inequívoca."""
        removals: List[Tuple[int, int, str]] = []
        corrections: List[str] = []

        for issue in issues:
            if "has no matching opener" not in issue.message and "não tem abertura correspondente" not in issue.message:
                continue
            match = re.search(
                r"'([)\]}])' (?:has no matching opener|não tem abertura correspondente)",
                issue.message,
            )
            if not match or issue.line is None or issue.column is None:
                continue
            removals.append((issue.line, issue.column, match.group(1)))

        if not removals:
            return (code, corrections)

        lines = code.split('\n')
        for line_no, column_no, closer in sorted(removals, reverse=True):
            line_idx = line_no - 1
            column_idx = column_no - 1
            if not (0 <= line_idx < len(lines)):
                continue
            line = lines[line_idx]
            if not (0 <= column_idx < len(line)):
                continue
            if line[column_idx] != closer:
                continue
            lines[line_idx] = line[:column_idx] + line[column_idx + 1:]
            corrections.append(
                f"Removed unmatched '{closer}' on line {line_no}"
            )

        if corrections:
            return ('\n'.join(lines), corrections)
        return (code, corrections)

    def _fix_trailing_javascript_step_closure(
        self,
        code: str,
        issues: List[ValidationIssue],
    ) -> Tuple[str, List[str]]:
        """Fecha step Cucumber JS/TS truncado no final do arquivo."""
        step_line_numbers: set[int] = set()
        for issue in issues:
            if (
                ("opened on line" in issue.message and "instead of" in issue.message)
                or ("aberto na linha" in issue.message and "ao invés de" in issue.message)
            ):
                match = re.search(r"(?:opened on line|aberto na linha) (\d+)", issue.message)
                if match:
                    step_line_numbers.add(int(match.group(1)))
                continue
            if ("was not closed" in issue.message or "não foi fechado" in issue.message) and issue.line is not None:
                step_line_numbers.add(issue.line)

        if not step_line_numbers:
            return (code, [])

        lines = code.rstrip().splitlines()
        if not lines:
            return (code, [])

        step_open_re = re.compile(
            r"^\s*(Given|When|Then|And|But)\s*\(.*\b(?:async\s+function|function)\b.*\{\s*$"
        )
        has_step_mismatch = False
        for line_no in step_line_numbers:
            idx = line_no - 1
            if 0 <= idx < len(lines) and step_open_re.match(lines[idx].strip()):
                has_step_mismatch = True
                break
        if not has_step_mismatch:
            return (code, [])

        trimmed = list(lines)
        removed_semicolon_only = False
        while trimmed and trimmed[-1].strip() in {"", ";"}:
            if trimmed[-1].strip() == ";":
                removed_semicolon_only = True
            trimmed.pop()

        if not removed_semicolon_only:
            return (code, [])

        if trimmed and trimmed[-1].strip().endswith("});"):
            return (code, [])

        trimmed.append("});")
        fixed = "\n".join(trimmed)
        if code.endswith("\n"):
            fixed += "\n"
        return (
            fixed,
            ["Closed truncated JS/TS step definition at the end with `});`"],
        )
    
    def _fix_unclosed_brackets(self, code: str, issues: List[ValidationIssue]) -> Tuple[str, List[str]]:
        """Adiciona parênteses/chaves/colchetes faltando no final."""
        corrections = []
        
        # Detectar quais brackets estão faltando
        missing_brackets = []
        for issue in issues:
            if "was not closed" in issue.message or "não foi fechado" in issue.message:
                # Extrair o bracket do erro: "'(' não foi fechado"
                match = re.search(r"'([(\[{])' (?:was not closed|não foi fechado)", issue.message)
                if match:
                    opener = match.group(1)
                    pairs = {"(": ")", "[": "]", "{": "}"}
                    missing_brackets.append(pairs[opener])
        
        if not missing_brackets:
            return (code, corrections)
        
        # Adicionar brackets faltando ao final (ordem reversa de abertura)
        fixed = code.rstrip()
        for closer in reversed(missing_brackets):
            fixed += closer
            corrections.append(f"Adicionado '{closer}' ao final")
        
        return (fixed, corrections)
    
    def _fix_unclosed_strings(self, code: str, issues: List[ValidationIssue]) -> Tuple[str, List[str]]:
        """Fecha strings não fechadas."""
        corrections = []
        lines = code.split('\n')
        
        for issue in issues:
            if "String" in issue.message and "não fechada" in issue.message:
                # Detectar tipo de aspas
                if '"' in issue.message:
                    quote = '"'
                elif "'" in issue.message:
                    quote = "'"
                else:
                    continue
                
                if issue.line is not None:
                    line_idx = issue.line - 1
                    if 0 <= line_idx < len(lines):
                        line = lines[line_idx]
                        # Contar aspas não escapadas
                        count = len(re.findall(f'(?<!\\\\){quote}', line))
                        if count % 2 != 0:  # Ímpar = não fechada
                            # Adicionar aspas no final da linha
                            lines[line_idx] = line.rstrip() + quote
                            corrections.append(f"Closed string with {quote} on line {issue.line}")
        
        if corrections:
            return ('\n'.join(lines), corrections)
        return (code, corrections)
    
    def _fix_missing_ends(self, code: str, issues: List[ValidationIssue]) -> Tuple[str, List[str]]:
        """Adiciona 'end' faltando em Ruby."""
        corrections = []
        
        for issue in issues:
            lowered = issue.message.lower()
            if "'end'" in lowered and ("missing" in lowered or "faltam" in lowered):
                # Extrair quantos 'end' faltam: "Faltam 2 'end'"
                match = re.search(r'(?:missing|faltam) (\d+)', lowered)
                if match:
                    count = int(match.group(1))
                    code = code.rstrip()
                    for _ in range(count):
                        code += "\nend"
                    corrections.append(f"Added {count} 'end' at the end")
                    break
        
        return (code, corrections)


def validate_and_fix(code: str, language: str = "auto") -> Tuple[str, bool, List[str], List[ValidationIssue]]:
    """
    Função helper: valida e corrige automaticamente se possível.
    
    Returns:
        (código_final, foi_corrigido, correções_feitas, issues_restantes)
    """
    validator = SyntaxValidator()
    fixer = SyntaxFixer()
    
    # Primeira validação
    issues = validator.validate(code, language)
    
    # Tentar corrigir
    fixed_code, was_fixed, corrections = fixer.fix(code, issues, language)
    
    if was_fixed:
        # Revalidar após correções
        remaining_issues = validator.validate(fixed_code, language)
        return (fixed_code, True, corrections, remaining_issues)
    
    return (code, False, [], issues)


if __name__ == "__main__":
    # Testes rápidos
    test_cases = [
        ("const x = (1 + 2;", "javascript", False),
        ("const x = '123;", "javascript", False),
        ("async function test() { return 1; }", "javascript", False),  # warning, não error
        ("public void test() {", "java", False),
        ("if condition\n  puts 'ok'", "ruby", False),
    ]
    
    validator = SyntaxValidator()
    for code, lang, should_pass in test_cases:
        issues = validator.validate(code, lang)
        has_errors = any(i.severity == ValidationSeverity.ERROR for i in issues)
        status = "✅" if (not has_errors) == should_pass else "❌"
        print(f"{status} {lang}: {code[:50]}")
        for issue in issues:
            print(f"  {issue}")
    
    # Testes do Fixer
    print("\n" + "="*60)
    print("TESTES DO SYNTAX FIXER:")
    print("="*60)
    
    fixer_tests = [
        ("const x = (1 + 2;", "javascript"),
        ("const name = 'John;", "javascript"),
        ("function test() { return 1;", "javascript"),
        ("if condition\n  puts 'ok'", "ruby"),
    ]
    
    for code, lang in fixer_tests:
        print(f"\n📝 Original ({lang}):")
        print(f"  {code[:60]}")
        
        fixed_code, was_fixed, corrections, remaining = validate_and_fix(code, lang)
        
        if was_fixed:
            print(f"✅ Corrigido automaticamente:")
            for corr in corrections:
                print(f"  • {corr}")
            print(f"  Resultado: {fixed_code[:60]}")
            
            if remaining:
                errors = [i for i in remaining if i.severity == ValidationSeverity.ERROR]
                if errors:
                    print(f"⚠️  {len(errors)} erro(s) ainda restante(s)")
                else:
                    print(f"✓ Código válido após correções!")
        else:
            print(f"❌ Não foi possível corrigir automaticamente")

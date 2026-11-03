"""
Validadores específicos por linguagem para detectar problemas comuns em código gerado.

Cada validador detecta:
- Sintaxe da linguagem errada (ex: TypeScript em arquivo Java)
- Padrões problemáticos específicos (pending steps, imports inválidos)
- Estrutura incorreta para o framework de testes
"""
import re
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum

from src.core.syntax_validator import mask_strings_and_comments


class ValidationSeverity(Enum):
    """Severidade da validação."""
    ERROR = "error"      # Bloqueante - código não vai funcionar
    WARNING = "warning"  # Problemático mas pode funcionar
    INFO = "info"        # Sugestão de melhoria


@dataclass
class ValidationIssue:
    """Representa um problema encontrado na validação."""
    severity: ValidationSeverity
    message: str
    line: Optional[int] = None
    pattern: Optional[str] = None
    suggestion: Optional[str] = None


_GENERIC_PLACEHOLDER_PATTERNS = [
    (r"(?i)write code here", "Placeholder scaffold comment"),
    # Marcador de código TODO/FIXME/HACK/XXX — NÃO a palavra de DOMÍNIO "todo".
    # Um app TodoMVC usa "todo item"/"todo list"/"Todo item" em comentários e strings
    # legitimamente; o `\bTODO\b` com IGNORECASE acusava isso como placeholder (FP que
    # bloqueava o gate). Agora casa apenas a FORMA de tag:
    #   • TODO/FIXME/HACK/XXX em CAIXA ALTA (convenção de marcador), ou
    #   • todo/fixme/hack seguido de ':' ou '(' (ex.: "todo:", "fixme("), ou
    #   • todo/fixme seguido de intenção (implement/fix/add/...).
    # "todo"/"Todo"/"todos" como SUBSTANTIVO não casa.
    (
        r"\b(?:TODO|FIXME|HACK|XXX)\b"
        r"|(?i:\b(?:todo|fixme|hack)\b\s*[:(])"
        r"|(?i:\b(?:todo|fixme)\b[\s:_-]+(?:implement|fix|add|handle|replace|complete|fill|finish))",
        "TODO/FIXME marker",
    ),
    (
        r"(?i)\bplaceholder\b\s*:|\bplaceholder\s+(?:implementation|code|stub|step|logic|scaffold)\b",
        "Placeholder marker",
    ),
    (r"(?i)intentionally minimal", "Intentionally minimal implementation"),
    (r"(?i)avoid undefined-step errors", "Step added only to silence undefined-step failures"),
]


_NODE_LOW_FIDELITY_SUT_FAKE_PATTERNS = [
    (
        r"(?:from\s+['\"]express['\"]|require\(\s*['\"]express['\"]\s*\))[\s\S]{0,800}\bexpress\s*\(\s*\)",
        "step definition creates a local Express app",
    ),
    (
        r"\b(?:in-memory|in memory)\b.{0,120}\b(?:collection|data|response|stub|fallback)\b"
        r"|\b(?:stub|simulate|simulated)\b.{0,120}\b(?:response|api|server|endpoint)\b",
        "step definition describes a simulated/in-memory system under test",
    ),
    (
        r"\b(?:__local[A-Za-z0-9_]*|_scenes|localInserted[A-Za-z0-9_]*)\b",
        "step definition keeps API fixtures in local memory instead of the real app state",
    ),
    (
        r"\bthis\.[A-Za-z_$][\w$]*\s*=\s*\{\s*status\s*:\s*(?:200|201|204|400|401|404)\b"
        r"|\bresponse\s*=\s*\{\s*status\s*:\s*(?:200|201|204|400|401|404)\b",
        "step definition fabricates an HTTP response object",
    ),
    (
        r"\b(?:dummy|fake|test)\s+(?:Authorization|auth|token)\b"
        r"|\bBearer\s+test-token\b"
        r"|\bauthToken\b[^;\n]*['\"]test-token['\"]",
        "step definition uses a hardcoded fake auth token",
    ),
    (
        r"\bminimal\s+(?:payload|body|scene|entity|fixture|representation)\b",
        "step definition creates an underspecified fixture payload",
    ),
]


def _line_number(code: str, match_start: int) -> int:
    return code[:match_start].count('\n') + 1


def _find_pattern_issues(
    code: str,
    pattern_specs: List[tuple[str, str]],
    *,
    severity: ValidationSeverity,
    message_prefix: str,
    suggestion: Optional[str] = None,
) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    for pattern, desc in pattern_specs:
        matches = list(re.finditer(pattern, code, re.MULTILINE | re.IGNORECASE))
        for match in matches:
            issues.append(ValidationIssue(
                severity=severity,
                message=f"{message_prefix}: {desc}",
                line=_line_number(code, match.start()),
                pattern=pattern,
                suggestion=suggestion,
            ))
    return issues


def _extract_comment_fragments(code: str) -> List[tuple[int, str]]:
    """Extrai apenas comentários reais, ignorando marcadores dentro de strings."""
    fragments: List[tuple[int, str]] = []
    in_block_comment = False

    for line_num, line in enumerate(code.splitlines(), 1):
        i = 0
        in_single = False
        in_double = False
        in_backtick = False
        escaped = False

        while i < len(line):
            if in_block_comment:
                end = line.find("*/", i)
                if end == -1:
                    fragments.append((line_num, line[i:]))
                    i = len(line)
                    continue
                fragments.append((line_num, line[i:end]))
                in_block_comment = False
                i = end + 2
                continue

            ch = line[i]
            nxt = line[i + 1] if i + 1 < len(line) else ""

            if escaped:
                escaped = False
                i += 1
                continue

            if (in_single or in_double or in_backtick) and ch == "\\":
                escaped = True
                i += 1
                continue

            if not in_double and not in_backtick and ch == "'":
                in_single = not in_single
                i += 1
                continue

            if not in_single and not in_backtick and ch == '"':
                in_double = not in_double
                i += 1
                continue

            if not in_single and not in_double and ch == "`":
                in_backtick = not in_backtick
                i += 1
                continue

            if in_single or in_double or in_backtick:
                i += 1
                continue

            if ch == "#" and (i == 0 or line[i - 1].isspace()):
                fragments.append((line_num, line[i + 1:]))
                break

            if ch == "/" and nxt == "/":
                fragments.append((line_num, line[i + 2:]))
                break

            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue

            i += 1

    return fragments


def _find_generic_placeholder_issues(code: str) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    for line_num, comment_text in _extract_comment_fragments(code):
        for pattern, desc in _GENERIC_PLACEHOLDER_PATTERNS:
            # Sensibilidade a maiúsculas é decidida POR padrão (via `(?i)`/`(?i:...)`),
            # não forçada globalmente — o marcador TODO precisa distinguir CAIXA ALTA.
            if not re.search(pattern, comment_text):
                continue
            issues.append(ValidationIssue(
                severity=ValidationSeverity.ERROR,
                message=f"Problematic pattern: {desc}",
                line=line_num,
                pattern=pattern,
                suggestion="Replace comments/placeholders with a real executable implementation",
            ))
    return issues


def node_low_fidelity_sut_fake_hits(code: str) -> List[tuple[str, int, str]]:
    """Return Node/TS signals that a step file is replacing the real SUT."""
    hits: List[tuple[str, int, str]] = []
    seen: set[tuple[str, int]] = set()
    for pattern, desc in _NODE_LOW_FIDELITY_SUT_FAKE_PATTERNS:
        for match in re.finditer(pattern, code or "", re.MULTILINE | re.IGNORECASE):
            line_num = _line_number(code or "", match.start())
            key = (desc, line_num)
            if key in seen:
                continue
            seen.add(key)
            hits.append((desc, line_num, pattern))
    return hits


def _wrong_language_issues(
    code: str,
    language: str,
    patterns: List[tuple[str, str]],
    *,
    message_suffix: str = "",
    suggestion: Optional[str] = None,
) -> List[ValidationIssue]:
    """Detecta sintaxe de OUTRA linguagem — apenas em CÓDIGO real.

    Roda sobre o código com strings/comentários mascarados (offsets preservados),
    para não acusar como contaminação, por exemplo, JavaScript embutido numa string
    Ruby: `page.execute_script("const x = ...")`. Contaminação de verdade (o modelo
    devolve um arquivo TS/JS para um alvo Ruby) aparece como código de topo e continua
    sendo detectada.
    """
    scan = mask_strings_and_comments(code, language)
    issues: List[ValidationIssue] = []
    for pattern, desc in patterns:
        for match in re.finditer(pattern, scan, re.MULTILINE):
            issues.append(ValidationIssue(
                severity=ValidationSeverity.ERROR,
                message=f"Wrong language: {desc}{message_suffix}",
                line=_line_number(scan, match.start()),
                pattern=pattern,
                suggestion=suggestion,
            ))
    return issues


class LanguageValidator:
    """Classe base para validadores de linguagem."""
    
    def validate(self, code: str) -> List[ValidationIssue]:
        """Valida código e retorna lista de issues."""
        raise NotImplementedError


class JavaValidator(LanguageValidator):
    """Validador para código Java com Cucumber."""

    FORBIDDEN_OBJECT_HELPER_NAMES = {
        "wait",
        "notify",
        "notifyAll",
        "getClass",
    }
    
    # Padrões que indicam código na linguagem errada
    WRONG_LANGUAGE_PATTERNS = [
        (r"import\s*{[^}]+}\s*from", "TypeScript/ES6 import syntax"),
        (r"const\s+\w+\s*=", "JavaScript const declaration"),
        (r"let\s+\w+\s*=", "JavaScript let declaration"),
        (r"from\s+['\"]@cucumber/cucumber['\"]", "TypeScript Cucumber import"),
        (r"export\s+(default\s+)?function", "JavaScript export syntax"),
        (r"=>\s*{", "Arrow function (JavaScript/TypeScript)"),
        (r"async\s+function", "JavaScript async function"),
    ]
    
    # Padrões obrigatórios para Java+Cucumber
    REQUIRED_PATTERNS = [
        (r"import\s+io\.cucumber\.java", "Cucumber Java imports"),
    ]
    
    # Padrões problemáticos em Java. (Removido `@Given\s*\(\s*$` "Incomplete annotation":
    # anotações Cucumber multi-linha `@Given(\n  "x"\n)` são VÁLIDAS e davam falso
    # positivo; truncamento real é pego pela detecção de sintaxe + Docker.)
    PROBLEMATIC_PATTERNS = [
        (r"return\s+['\"]pending['\"]", "Pending step implementation"),
        (r"throw\s+new\s+PendingException", "Pending exception"),
    ]
    
    def validate(self, code: str) -> List[ValidationIssue]:
        issues = []
        lines = code.split('\n')
        
        # 1. Detecta sintaxe da linguagem errada (só em código real, não em strings)
        issues.extend(_wrong_language_issues(
            code, "java", self.WRONG_LANGUAGE_PATTERNS,
            message_suffix=" detected in Java file",
            suggestion="Use Java syntax instead: import io.cucumber.java.en.*;",
        ))
        
        # 2. Import obrigatório do Cucumber. Se as anotações @Given/@When/@Then já
        # existem mas o import literal `io.cucumber.java` não aparece (uso totalmente
        # qualificado, wildcard, ou glue alternativo), rebaixa para WARNING — a resolução
        # real do import é do compilador (Docker é a fonte de verdade). Paridade com o
        # NodeValidator.
        if not re.search(r"import\s+io\.cucumber\.java", code):
            has_annotations = bool(re.search(r"@(?:Given|When|Then|And|But)\b", code))
            issues.append(ValidationIssue(
                severity=ValidationSeverity.WARNING if has_annotations else ValidationSeverity.ERROR,
                message="Missing required Cucumber Java imports",
                suggestion="Add: import io.cucumber.java.en.*;",
            ))
        
        # 3. Detecta padrões problemáticos
        for pattern, desc in self.PROBLEMATIC_PATTERNS:
            matches = list(re.finditer(pattern, code, re.MULTILINE | re.IGNORECASE))
            for match in matches:
                line_num = code[:match.start()].count('\n') + 1
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Problematic pattern: {desc}",
                    line=line_num,
                    pattern=pattern,
                    suggestion="Implement the step with real code, not pending"
                ))
        issues.extend(self._find_forbidden_object_method_names(code))
        issues.extend(_find_generic_placeholder_issues(code))
        return issues

    def _find_forbidden_object_method_names(self, code: str) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []
        method_re = re.compile(
            r"\b(?:public|protected|private)\s+"
            r"(?:static\s+)?(?:final\s+)?[\w<>\[\].?,\s]+\s+"
            r"(wait|notify|notifyAll|getClass)\s*\(",
            re.MULTILINE,
        )
        for match in method_re.finditer(code):
            method_name = match.group(1)
            issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Java helper method `{method_name}()` collides with final java.lang.Object method",
                    line=_line_number(code, match.start(1)),
                    pattern=method_re.pattern,
                    suggestion=f"Rename `{method_name}()` to a domain-specific helper name",
                )
            )
        return issues


class RubyValidator(LanguageValidator):
    """Validador para código Ruby com Cucumber."""
    
    WRONG_LANGUAGE_PATTERNS = [
        (r"import\s*{[^}]+}\s*from", "TypeScript/ES6 import syntax"),
        (r"const\s+\w+\s*=", "JavaScript const declaration"),
        (r"let\s+\w+\s*=", "JavaScript let declaration"),
        (r"function\s+\w+\s*\(", "JavaScript function syntax"),
        (r"import\s+\w+\s+from", "ES6 import syntax"),
        (r"=>\s*{", "Arrow function (JavaScript/TypeScript)"),
    ]
    
    REQUIRED_PATTERNS = [
        (r"(Given|When|Then)\s*\(", "Cucumber step definitions"),
    ]
    
    PROBLEMATIC_PATTERNS = [
        (r"pending\s*\(", "Pending step implementation"),
        (r"raise\s+['\"]pending['\"]", "Pending exception"),
    ]
    
    def validate(self, code: str) -> List[ValidationIssue]:
        issues = []
        
        # 1. Detecta sintaxe errada (só em código real, não em strings/comentários)
        issues.extend(_wrong_language_issues(
            code, "ruby", self.WRONG_LANGUAGE_PATTERNS,
            message_suffix=" detected in Ruby file",
            suggestion="Use Ruby syntax: Given('pattern') do |param| ... end",
        ))
        
        # 2. Verifica padrões obrigatórios
        for pattern, desc in self.REQUIRED_PATTERNS:
            if not re.search(pattern, code):
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    message=f"Missing {desc}",
                    pattern=pattern,
                    suggestion="Add step definitions with Given/When/Then"
                ))
        
        # 3. Detecta padrões problemáticos
        for pattern, desc in self.PROBLEMATIC_PATTERNS:
            matches = list(re.finditer(pattern, code, re.MULTILINE | re.IGNORECASE))
            for match in matches:
                line_num = code[:match.start()].count('\n') + 1
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Problematic pattern: {desc}",
                    line=line_num,
                    pattern=pattern,
                    suggestion="Implement the step with real code"
                ))
        issues.extend(_find_generic_placeholder_issues(code))
        return issues


class NodeValidator(LanguageValidator):
    """Validador para código Node.js/TypeScript com Cucumber."""
    
    WRONG_LANGUAGE_PATTERNS = [
        (r"import\s+io\.cucumber", "Java Cucumber import"),
        (r"require\s*\(\s*['\"]cucumber['\"]", "Ruby-style require"),
    ]
    
    REQUIRED_PATTERNS = [
        (r"(Given|When|Then)\s*\(", "Cucumber step definitions"),
    ]

    # O import do Cucumber é frequentemente MULTI-LINHA (idiomático):
    #     import {
    #       Given, When, Then, Before, After
    #     } from '@cucumber/cucumber';
    # Um `re.search` sem DOTALL não casava isso e gerava falso positivo "Missing
    # Cucumber JavaScript import" em código válido. Usamos DOTALL (lazy) para tolerar
    # a quebra de linha entre `import`/`require` e o módulo.
    CUCUMBER_IMPORT_RE = re.compile(r"(?:import|require)[\s\S]*?@cucumber/cucumber")

    PROBLEMATIC_PATTERNS = [
        (r"return\s+['\"]pending['\"]", "Pending step"),
        (r"throw\s+new\s+Error\s*\(\s*['\"]pending", "Pending error"),
    ]

    INVALID_SYNTAX_PATTERNS = [
        (r"(?<![\w$])this\s*=", "Invalid assignment to `this`"),
        (r"\(\s*this\s+as\s+[^)]+\)\s*=", "Invalid assignment to TypeScript `this` assertion"),
    ]

    def validate(self, code: str) -> List[ValidationIssue]:
        issues = []

        # 1. Detecta sintaxe errada (só em código real, não em strings/comentários)
        issues.extend(_wrong_language_issues(
            code, "javascript", self.WRONG_LANGUAGE_PATTERNS,
            suggestion="Use: import { Given, When, Then } from '@cucumber/cucumber';",
        ))

        # 2. Verifica padrões obrigatórios (step definitions)
        for pattern, desc in self.REQUIRED_PATTERNS:
            if not re.search(pattern, code):
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Missing {desc}",
                    pattern=pattern,
                    suggestion="Add Cucumber imports and step definitions"
                ))

        # 2b. Import do Cucumber (multi-linha aware). Se os step defs existem mas o
        # import literal '@cucumber/cucumber' não aparece (ex.: o projeto re-exporta
        # Given/When/Then de um wrapper de suporte), isso é apenas WARNING — o Docker
        # é a autoridade final sobre resolução de import.
        if not self.CUCUMBER_IMPORT_RE.search(code):
            has_steps = bool(re.search(r"(Given|When|Then)\s*\(", code))
            issues.append(ValidationIssue(
                severity=ValidationSeverity.WARNING if has_steps else ValidationSeverity.ERROR,
                message="Missing Cucumber JavaScript import",
                suggestion="Import Given/When/Then from '@cucumber/cucumber' (or the project's step wrapper)",
            ))
        
        # 3. Detecta padrões problemáticos
        for pattern, desc in self.PROBLEMATIC_PATTERNS:
            matches = list(re.finditer(pattern, code, re.MULTILINE | re.IGNORECASE))
            for match in matches:
                line_num = code[:match.start()].count('\n') + 1
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Problematic pattern: {desc}",
                    line=line_num,
                    pattern=pattern,
                    suggestion="Implement the step with real code"
                ))
        issues.extend(self._find_invalid_syntax_patterns(code))
        issues.extend(self._find_low_fidelity_sut_fakes(code))
        issues.extend(_find_generic_placeholder_issues(code))
        return issues

    def _find_invalid_syntax_patterns(self, code: str) -> List[ValidationIssue]:
        scan = mask_strings_and_comments(code, "typescript")
        issues: List[ValidationIssue] = []
        for pattern, desc in self.INVALID_SYNTAX_PATTERNS:
            for match in re.finditer(pattern, scan, re.MULTILINE):
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Invalid JavaScript/TypeScript syntax: {desc}",
                    line=_line_number(scan, match.start()),
                    pattern=pattern,
                    suggestion="Do not assign to `this`; initialize fields on `this` or use module-scoped variables",
                ))
        return issues

    def _find_low_fidelity_sut_fakes(self, code: str) -> List[ValidationIssue]:
        return [
            ValidationIssue(
                severity=ValidationSeverity.WARNING,
                message=f"Possible system-under-test fake: {desc}",
                line=line_num,
                pattern=pattern,
                suggestion="Use the project's real app/server, auth helpers and fixture factories instead",
            )
            for desc, line_num, pattern in node_low_fidelity_sut_fake_hits(code)
        ]


def get_validator(language: str) -> Optional[LanguageValidator]:
    """Factory para obter validador apropriado."""
    validators = {
        "java": JavaValidator,
        "ruby": RubyValidator,
        "javascript": NodeValidator,
        "typescript": NodeValidator,
    }
    
    validator_class = validators.get(language.lower())
    return validator_class() if validator_class else None


def validate_code(code: str, language: str) -> Dict:
    """
    Valida código e retorna relatório.
    
    Returns:
        {
            "valid": bool,
            "issues": List[ValidationIssue],
            "errors": int,
            "warnings": int,
            "summary": str
        }
    """
    validator = get_validator(language)
    if not validator:
        return {
            "valid": True,
            "issues": [],
            "errors": 0,
            "warnings": 0,
            "summary": f"No validator available for {language}"
        }
    
    issues = validator.validate(code)
    errors = sum(1 for i in issues if i.severity == ValidationSeverity.ERROR)
    warnings = sum(1 for i in issues if i.severity == ValidationSeverity.WARNING)
    
    summary_parts = []
    if errors > 0:
        summary_parts.append(f"{errors} error(s)")
    if warnings > 0:
        summary_parts.append(f"{warnings} warning(s)")
    
    summary = ", ".join(summary_parts) if summary_parts else "No issues"
    
    return {
        "valid": errors == 0,
        "issues": issues,
        "errors": errors,
        "warnings": warnings,
        "summary": summary
    }

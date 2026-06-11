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
    (r"(?://|#|/\*|\*)[^\n]*write code here", "Placeholder scaffold comment"),
    (r"(?://|#|/\*|\*)[^\n]*\bTODO\b", "TODO marker"),
    (r"(?://|#|/\*|\*)[^\n]*\bplaceholder\b", "Placeholder marker"),
    (r"(?://|#|/\*|\*)[^\n]*intentionally minimal", "Intentionally minimal implementation"),
    (r"(?://|#|/\*|\*)[^\n]*avoid undefined-step errors", "Step added only to silence undefined-step failures"),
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


def _find_generic_placeholder_issues(code: str) -> List[ValidationIssue]:
    return _find_pattern_issues(
        code,
        _GENERIC_PLACEHOLDER_PATTERNS,
        severity=ValidationSeverity.ERROR,
        message_prefix="Problematic pattern",
        suggestion="Replace comments/placeholders with a real executable implementation",
    )


class LanguageValidator:
    """Classe base para validadores de linguagem."""
    
    def validate(self, code: str) -> List[ValidationIssue]:
        """Valida código e retorna lista de issues."""
        raise NotImplementedError


class JavaValidator(LanguageValidator):
    """Validador para código Java com Cucumber."""
    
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
    
    # Padrões problemáticos em Java
    PROBLEMATIC_PATTERNS = [
        (r"return\s+['\"]pending['\"]", "Pending step implementation"),
        (r"throw\s+new\s+PendingException", "Pending exception"),
        (r"@Given\s*\(\s*$", "Incomplete annotation"),
    ]
    
    def validate(self, code: str) -> List[ValidationIssue]:
        issues = []
        lines = code.split('\n')
        
        # 1. Detecta sintaxe da linguagem errada
        for pattern, desc in self.WRONG_LANGUAGE_PATTERNS:
            matches = list(re.finditer(pattern, code, re.MULTILINE))
            for match in matches:
                line_num = code[:match.start()].count('\n') + 1
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Wrong language: {desc} detected in Java file",
                    line=line_num,
                    pattern=pattern,
                    suggestion="Use Java syntax instead: import io.cucumber.java.en.*;"
                ))
        
        # 2. Verifica padrões obrigatórios
        for pattern, desc in self.REQUIRED_PATTERNS:
            if not re.search(pattern, code):
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Missing required {desc}",
                    pattern=pattern,
                    suggestion="Add: import io.cucumber.java.en.*;"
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
        issues.extend(_find_generic_placeholder_issues(code))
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
        
        # 1. Detecta sintaxe errada
        for pattern, desc in self.WRONG_LANGUAGE_PATTERNS:
            matches = list(re.finditer(pattern, code, re.MULTILINE))
            for match in matches:
                line_num = code[:match.start()].count('\n') + 1
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Wrong language: {desc} detected in Ruby file",
                    line=line_num,
                    pattern=pattern,
                    suggestion="Use Ruby syntax: Given('pattern') do |param| ... end"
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
        (r"(import|require).*@cucumber/cucumber", "Cucumber JavaScript import"),
        (r"(Given|When|Then)\s*\(", "Cucumber step definitions"),
    ]
    
    PROBLEMATIC_PATTERNS = [
        (r"return\s+['\"]pending['\"]", "Pending step"),
        (r"throw\s+new\s+Error\s*\(\s*['\"]pending", "Pending error"),
    ]
    
    def validate(self, code: str) -> List[ValidationIssue]:
        issues = []
        
        # 1. Detecta sintaxe errada
        for pattern, desc in self.WRONG_LANGUAGE_PATTERNS:
            matches = list(re.finditer(pattern, code, re.MULTILINE))
            for match in matches:
                line_num = code[:match.start()].count('\n') + 1
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Wrong language: {desc}",
                    line=line_num,
                    pattern=pattern,
                    suggestion="Use: import { Given, When, Then } from '@cucumber/cucumber';"
                ))
        
        # 2. Verifica padrões obrigatórios
        for pattern, desc in self.REQUIRED_PATTERNS:
            if not re.search(pattern, code):
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Missing {desc}",
                    pattern=pattern,
                    suggestion="Add Cucumber imports and step definitions"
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


class PythonValidator(LanguageValidator):
    """Validador para código Python com Behave."""
    
    WRONG_LANGUAGE_PATTERNS = [
        (r"import\s*{[^}]+}\s*from", "JavaScript/TypeScript import"),
        (r"const\s+\w+\s*=", "JavaScript const"),
        (r"function\s+\w+", "JavaScript function"),
    ]
    
    REQUIRED_PATTERNS = [
        (r"from\s+behave\s+import", "Behave imports"),
        (r"@(given|when|then)", "Behave decorators"),
    ]
    
    PROBLEMATIC_PATTERNS = [
        (r"raise\s+NotImplementedError", "Not implemented step"),
        (r"pass\s*$", "Empty step implementation"),
    ]
    
    def validate(self, code: str) -> List[ValidationIssue]:
        issues = []
        
        # 1. Detecta sintaxe errada
        for pattern, desc in self.WRONG_LANGUAGE_PATTERNS:
            matches = list(re.finditer(pattern, code, re.MULTILINE))
            for match in matches:
                line_num = code[:match.start()].count('\n') + 1
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    message=f"Wrong language: {desc}",
                    line=line_num,
                    pattern=pattern
                ))
        
        # 2. Verifica padrões obrigatórios
        for pattern, desc in self.REQUIRED_PATTERNS:
            if not re.search(pattern, code, re.IGNORECASE):
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    message=f"Missing {desc}",
                    pattern=pattern
                ))
        
        # 3. Detecta padrões problemáticos
        for pattern, desc in self.PROBLEMATIC_PATTERNS:
            matches = list(re.finditer(pattern, code, re.MULTILINE))
            for match in matches:
                line_num = code[:match.start()].count('\n') + 1
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    message=f"Incomplete: {desc}",
                    line=line_num,
                    pattern=pattern
                ))
        issues.extend(_find_generic_placeholder_issues(code))
        return issues


def get_validator(language: str) -> Optional[LanguageValidator]:
    """Factory para obter validador apropriado."""
    validators = {
        "java": JavaValidator,
        "ruby": RubyValidator,
        "javascript": NodeValidator,
        "typescript": NodeValidator,
        "python": PythonValidator,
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

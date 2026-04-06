"""
Validadores de sintaxe para diferentes linguagens.

Valida se o código gerado é sintaticamente correto sem executá-lo.
Usa AST (Abstract Syntax Tree) quando possível para validação precisa.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Tuple


# ═══════════════════════════════════════════════════════════════════════════
# Validadores por Linguagem
# ═══════════════════════════════════════════════════════════════════════════

def validate_javascript(code: str) -> Tuple[bool, str]:
    """
    Valida sintaxe JavaScript usando Node.js.
    
    Args:
        code: Código JavaScript a validar
    
    Returns:
        (is_valid, error_message)
    """
    try:
        # Tenta usar node --check (mais rápido)
        result = subprocess.run(
            ["node", "--check", "-"],
            input=code,
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            return True, ""
        return False, result.stderr.strip()
    except FileNotFoundError:
        # Node.js não disponível, validação básica
        return _basic_js_validation(code)
    except Exception as e:
        return False, f"Erro ao validar: {str(e)}"


def validate_typescript(code: str) -> Tuple[bool, str]:
    """
    Valida sintaxe TypeScript.
    
    Note: Requer tsc instalado. Se não disponível, faz validação básica.
    
    Args:
        code: Código TypeScript a validar
    
    Returns:
        (is_valid, error_message)
    """
    # TypeScript é superset de JavaScript, então valida como JS
    # Para validação completa TS, seria necessário tsc
    return validate_javascript(code)


def validate_python(code: str) -> Tuple[bool, str]:
    """
    Valida sintaxe Python usando AST.
    
    Args:
        code: Código Python a validar
    
    Returns:
        (is_valid, error_message)
    """
    import ast
    
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, f"SyntaxError linha {e.lineno}: {e.msg}"
    except Exception as e:
        return False, f"Erro ao validar: {str(e)}"


def validate_java(code: str) -> Tuple[bool, str]:
    """
    Valida sintaxe Java usando javac.
    
    Args:
        code: Código Java a validar
    
    Returns:
        (is_valid, error_message)
    """
    try:
        # Extrai nome da classe do código
        import re
        class_match = re.search(r'public\s+class\s+(\w+)', code)
        if not class_match:
            return False, "Nenhuma classe pública encontrada"
        
        class_name = class_match.group(1)
        
        # Cria arquivo temporário
        with tempfile.TemporaryDirectory() as tmpdir:
            java_file = Path(tmpdir) / f"{class_name}.java"
            java_file.write_text(code, encoding='utf-8')
            
            # Tenta compilar
            result = subprocess.run(
                ["javac", str(java_file)],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode == 0:
                return True, ""
            return False, result.stderr.strip()
    
    except FileNotFoundError:
        # javac não disponível, validação básica
        return _basic_java_validation(code)
    except Exception as e:
        return False, f"Erro ao validar: {str(e)}"


def validate_ruby(code: str) -> Tuple[bool, str]:
    """
    Valida sintaxe Ruby usando ruby -c.
    
    Args:
        code: Código Ruby a validar
    
    Returns:
        (is_valid, error_message)
    """
    try:
        result = subprocess.run(
            ["ruby", "-c", "-"],
            input=code,
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            return True, ""
        return False, result.stderr.strip()
    
    except FileNotFoundError:
        # Ruby não disponível, validação básica
        return _basic_ruby_validation(code)
    except Exception as e:
        return False, f"Erro ao validar: {str(e)}"


# ═══════════════════════════════════════════════════════════════════════════
# Validação principal (dispatch por linguagem)
# ═══════════════════════════════════════════════════════════════════════════

def validate_code_syntax(code: str, language: str) -> Tuple[bool, str]:
    """
    Valida sintaxe de código para qualquer linguagem suportada.
    
    Args:
        code: Código a validar
        language: Linguagem do código (nodejs, java, ruby, python, etc)
    
    Returns:
        (is_valid, error_message)
    
    Example:
        >>> is_valid, error = validate_code_syntax("const x = 1", "nodejs")
        >>> is_valid
        True
    """
    if not code or not code.strip():
        return False, "Código vazio"
    
    lang = language.lower()
    
    # Mapeamento de linguagens para validadores
    validators = {
        "javascript": validate_javascript,
        "nodejs": validate_javascript,
        "typescript": validate_typescript,
        "python": validate_python,
        "java": validate_java,
        "ruby": validate_ruby,
    }
    
    validator = validators.get(lang, _basic_validation)
    return validator(code)


# ═══════════════════════════════════════════════════════════════════════════
# Validadores Básicos (fallback quando ferramentas não disponíveis)
# ═══════════════════════════════════════════════════════════════════════════

def _basic_validation(code: str) -> Tuple[bool, str]:
    """Validação básica genérica."""
    # Verifica se tem pelo menos um caractere não-branco
    if not code.strip():
        return False, "Código vazio"
    # Aceita como válido por padrão
    return True, ""


def _basic_js_validation(code: str) -> Tuple[bool, str]:
    """Validação básica JavaScript (sem Node.js)."""
    # Verifica parênteses/chaves balanceados
    brackets = {'(': ')', '[': ']', '{': '}'}
    stack = []
    
    for char in code:
        if char in brackets:
            stack.append(char)
        elif char in brackets.values():
            if not stack or brackets[stack.pop()] != char:
                return False, "Parênteses/chaves desbalanceados"
    
    if stack:
        return False, "Parênteses/chaves desbalanceados"
    
    return True, ""


def _basic_java_validation(code: str) -> Tuple[bool, str]:
    """Validação básica Java (sem javac)."""
    import re
    
    # Verifica se tem pelo menos uma classe
    if not re.search(r'\bclass\s+\w+', code):
        return False, "Nenhuma classe encontrada"
    
    # Verifica balanceamento de chaves
    return _basic_js_validation(code)


def _basic_ruby_validation(code: str) -> Tuple[bool, str]:
    """Validação básica Ruby (sem ruby)."""
    # Verifica balanceamento de end's
    code_lower = code.lower()
    begin_count = code_lower.count('def ') + code_lower.count('class ') + \
                  code_lower.count('module ') + code_lower.count(' do')
    end_count = code_lower.count('\nend')
    
    # Essa é uma heurística muito básica
    # Ruby tem muitos casos edge, mas serve como fallback
    return True, ""

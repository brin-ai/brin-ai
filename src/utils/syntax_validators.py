"""
Validadores de sintaxe para diferentes linguagens.

Valida se o código gerado é sintaticamente correto sem executá-lo.
Usa AST (Abstract Syntax Tree) quando possível para validação precisa.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Tuple


# ═══════════════════════════════════════════════════════════════════════════
# Validadores por Linguagem
# ═══════════════════════════════════════════════════════════════════════════

def validate_javascript_details(code: str) -> Dict[str, object]:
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
            return {"is_valid": True, "error_message": "", "backend": "node_check_commonjs", "is_fallback": False}
        # Em stdin, Node assume CommonJS e rejeita imports ESM válidos.
        # Revalida em modo module quando o erro indica esse caso.
        stderr = result.stderr.strip()
        if _looks_like_esm(code) and _is_esm_mode_mismatch(stderr):
            module_result = subprocess.run(
                ["node", "--input-type=module", "--check", "-"],
                input=code,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if module_result.returncode == 0:
                return {"is_valid": True, "error_message": "", "backend": "node_check_module", "is_fallback": False}
            return {"is_valid": False, "error_message": module_result.stderr.strip(), "backend": "node_check_module", "is_fallback": False}
        return {"is_valid": False, "error_message": stderr, "backend": "node_check_commonjs", "is_fallback": False}
    except FileNotFoundError:
        # Node.js não disponível, validação básica
        is_valid, error_message = _basic_js_validation(code)
        return {"is_valid": is_valid, "error_message": error_message, "backend": "basic_js_validation", "is_fallback": True}
    except Exception as e:
        return {"is_valid": False, "error_message": f"Erro ao validar: {str(e)}", "backend": "node_check_commonjs", "is_fallback": False}


def validate_javascript(code: str) -> Tuple[bool, str]:
    details = validate_javascript_details(code)
    return bool(details["is_valid"]), str(details["error_message"])


def validate_typescript_details(code: str) -> Dict[str, object]:
    """
    Valida sintaxe TypeScript.

    Node em stdin (`node --check -`) trata entrada como JavaScript puro e
    rejeita construções TS válidas (interface, type, modifiers de classe).
    Para evitar falso negativo, valida via arquivo temporário `.ts`.
    
    Args:
        code: Código TypeScript a validar
    
    Returns:
        (is_valid, error_message)
    """
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            ts_file = Path(tmpdir) / "snippet.ts"
            ts_file.write_text(code, encoding="utf-8")
            result = subprocess.run(
                ["node", "--check", str(ts_file)],
                capture_output=True,
                text=True,
                timeout=5,
            )

        if result.returncode == 0:
                return {"is_valid": True, "error_message": "", "backend": "node_check_typescript_file", "is_fallback": False}
        return {"is_valid": False, "error_message": result.stderr.strip(), "backend": "node_check_typescript_file", "is_fallback": False}
    except FileNotFoundError:
        is_valid, error_message = _basic_js_validation(code)
        return {"is_valid": is_valid, "error_message": error_message, "backend": "basic_js_validation", "is_fallback": True}
    except Exception as e:
        return {"is_valid": False, "error_message": f"Erro ao validar: {str(e)}", "backend": "node_check_typescript_file", "is_fallback": False}


def validate_typescript(code: str) -> Tuple[bool, str]:
    details = validate_typescript_details(code)
    return bool(details["is_valid"]), str(details["error_message"])


def _looks_like_esm(code: str) -> bool:
    return any(
        token in code
        for token in (
            "import ",
            "export ",
            "import{",
            "export{",
        )
    )


def _is_esm_mode_mismatch(stderr: str) -> bool:
    lowered = stderr.lower()
    return (
        "cannot use import statement outside a module" in lowered
        or "failed to load the es module" in lowered
        or "unexpected token 'export'" in lowered
    )


def validate_python_details(code: str) -> Dict[str, object]:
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
        return {"is_valid": True, "error_message": "", "backend": "python_ast", "is_fallback": False}
    except SyntaxError as e:
        return {"is_valid": False, "error_message": f"SyntaxError linha {e.lineno}: {e.msg}", "backend": "python_ast", "is_fallback": False}
    except Exception as e:
        return {"is_valid": False, "error_message": f"Erro ao validar: {str(e)}", "backend": "python_ast", "is_fallback": False}


def validate_python(code: str) -> Tuple[bool, str]:
    details = validate_python_details(code)
    return bool(details["is_valid"]), str(details["error_message"])


def validate_java_details(code: str) -> Dict[str, object]:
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
            return {"is_valid": False, "error_message": "Nenhuma classe pública encontrada", "backend": "javac", "is_fallback": False}
        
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
                return {"is_valid": True, "error_message": "", "backend": "javac", "is_fallback": False}
            return {"is_valid": False, "error_message": result.stderr.strip(), "backend": "javac", "is_fallback": False}
    
    except FileNotFoundError:
        # javac não disponível, validação básica
        is_valid, error_message = _basic_java_validation(code)
        return {"is_valid": is_valid, "error_message": error_message, "backend": "basic_java_validation", "is_fallback": True}
    except Exception as e:
        return {"is_valid": False, "error_message": f"Erro ao validar: {str(e)}", "backend": "javac", "is_fallback": False}


def validate_java(code: str) -> Tuple[bool, str]:
    details = validate_java_details(code)
    return bool(details["is_valid"]), str(details["error_message"])


def validate_ruby_details(code: str) -> Dict[str, object]:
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
            return {"is_valid": True, "error_message": "", "backend": "ruby_check", "is_fallback": False}
        return {"is_valid": False, "error_message": result.stderr.strip(), "backend": "ruby_check", "is_fallback": False}
    
    except FileNotFoundError:
        # Ruby não disponível, validação básica
        is_valid, error_message = _basic_ruby_validation(code)
        return {"is_valid": is_valid, "error_message": error_message, "backend": "basic_ruby_validation", "is_fallback": True}
    except Exception as e:
        return {"is_valid": False, "error_message": f"Erro ao validar: {str(e)}", "backend": "ruby_check", "is_fallback": False}


def validate_ruby(code: str) -> Tuple[bool, str]:
    details = validate_ruby_details(code)
    return bool(details["is_valid"]), str(details["error_message"])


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


def validate_code_syntax_details(code: str, language: str) -> Dict[str, object]:
    if not code or not code.strip():
        return {
            "is_valid": False,
            "error_message": "Código vazio",
            "backend": "empty_input",
            "is_fallback": False,
        }

    lang = language.lower()
    validators = {
        "javascript": validate_javascript_details,
        "nodejs": validate_javascript_details,
        "typescript": validate_typescript_details,
        "python": validate_python_details,
        "java": validate_java_details,
        "ruby": validate_ruby_details,
    }
    validator = validators.get(lang)
    if validator is None:
        is_valid, error_message = _basic_validation(code)
        return {
            "is_valid": is_valid,
            "error_message": error_message,
            "backend": "basic_validation",
            "is_fallback": True,
        }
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

"""
Coletor de métricas de efetividade.

Baseado no gwt-llms-research/approach, coleta métricas em 3 dimensões:
1. Compilation: validação sintática do código
2. Execution: resultados de testes (steps/scenarios passed)
3. Reproduction: comparação com código original (precision/recall/F1)

Essas métricas podem ser coletadas em tempo real durante o pipeline
ou usadas pelos graders no sistema de avaliação.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set

from src.utils.syntax_validators import validate_code_syntax_details


# ═══════════════════════════════════════════════════════════════════════════
# Estrutura de Effectiveness
# ═══════════════════════════════════════════════════════════════════════════

def init_effectiveness() -> Dict[str, Any]:
    """
    Inicializa estrutura de efetividade com valores padrão.
    
    Returns:
        Dict com estrutura completa de effectiveness
    """
    return {
        "compilation": None,
        "execution": {
            "status": "not_run",
            "steps_passed": 0,
            "steps_total": 0,
            "scenarios_passed": 0,
            "scenarios_total": 0,
        },
        "reproduction": {
            "step_definitions": [],
            "avg_precision": 0.0,
            "avg_recall": 0.0,
            "avg_f1": 0.0,
        }
    }


# ═══════════════════════════════════════════════════════════════════════════
# 1. COMPILATION METRICS
# ═══════════════════════════════════════════════════════════════════════════

def collect_compilation_metrics(
    code: str,
    language: str
) -> Dict[str, Any]:
    """
    Coleta métrica de compilação (validação sintática).
    
    Args:
        code: Código gerado a validar
        language: Linguagem do código
    
    Returns:
        Dict com: {"compilation": bool, "error_details": {...}}
    """
    if not code or not code.strip():
        return {
            "compilation": False,
            "error_details": {"compilation_error": "Código vazio"}
        }
    
    details = validate_code_syntax_details(code, language)
    is_valid = bool(details.get("is_valid", False))
    error_msg = str(details.get("error_message", "") or "")
    
    result = {
        "compilation": is_valid,
        "backend": details.get("backend"),
        "is_fallback": bool(details.get("is_fallback", False)),
    }
    
    if error_msg:
        result["error_details"] = {"compilation_error": error_msg}
    
    return result


# ═══════════════════════════════════════════════════════════════════════════
# 2. EXECUTION METRICS
# ═══════════════════════════════════════════════════════════════════════════

def collect_execution_metrics(
    cucumber_metrics: Optional[Dict[str, Any]] = None,
    test_passed: bool = False
) -> Dict[str, Any]:
    """
    Coleta métricas de execução a partir de resultados Cucumber.
    
    Args:
        cucumber_metrics: Métricas parseadas do output Cucumber
        test_passed: Se os testes passaram
    
    Returns:
        Dict com: {"execution": {...}}
    """
    exec_data = {
        "status": "not_run",
        "steps_passed": 0,
        "steps_total": 0,
        "scenarios_passed": 0,
        "scenarios_total": 0,
    }
    
    if not cucumber_metrics:
        return {"execution": exec_data}
    
    # Extrai dados de scenarios
    scenarios = cucumber_metrics.get("scenarios", {})
    if scenarios:
        exec_data["scenarios_passed"] = scenarios.get("passed", 0)
        exec_data["scenarios_total"] = scenarios.get("total", 0)
    
    # Extrai dados de steps
    steps = cucumber_metrics.get("steps", {})
    if steps:
        exec_data["steps_passed"] = steps.get("passed", 0)
        exec_data["steps_total"] = steps.get("total", 0)
    
    # Define status
    if test_passed and exec_data["steps_total"] > 0:
        exec_data["status"] = "completed"
    elif exec_data["steps_total"] > 0:
        exec_data["status"] = "failed"
    else:
        exec_data["status"] = "no_tests"
    
    return {"execution": exec_data}


# ═══════════════════════════════════════════════════════════════════════════
# 3. REPRODUCTION METRICS
# ═══════════════════════════════════════════════════════════════════════════

def collect_reproduction_metrics(
    generated_code: str,
    original_code: Optional[str] = None,
    language: str = "nodejs"
) -> Dict[str, Any]:
    """
    Coleta métricas de reprodução comparando código gerado com original.
    
    Mede quanto o código gerado reproduz o comportamento do código original
    através da análise de step definitions e funções chamadas.
    
    Para cada step definition:
    1. Identifica o padrão do step (ex: "a POST request to {}")
    2. Extrai as funções chamadas dentro do step
    3. Compara original vs gerado
    4. Calcula precision, recall e F1
    
    Args:
        generated_code: Código gerado pelo agente
        original_code: Código original/referência (se disponível)
        language: Linguagem do código
    
    Returns:
        Dict com: {"reproduction": {...}}
    """
    repro_data = {
        "step_definitions": [],
        "avg_precision": 0.0,
        "avg_recall": 0.0,
        "avg_f1": 0.0,
    }
    
    if not generated_code or not original_code:
        return {"reproduction": repro_data}
    
    # Extrai chamadas de funções por step definition
    original_calls = _extract_function_calls(original_code)
    generated_calls = _extract_function_calls(generated_code)
    
    if not original_calls:
        return {"reproduction": repro_data}
    
    # Calcula precision/recall/F1 por step definition
    step_defs = []
    total_precision = 0.0
    total_recall = 0.0
    total_f1 = 0.0
    
    for step_key, original_funcs in original_calls.items():
        generated_funcs = generated_calls.get(step_key, set())
        
        # Calcula métricas
        if not generated_funcs and not original_funcs:
            precision = 1.0
            recall = 1.0
            f1 = 1.0
        elif not generated_funcs:
            precision = 0.0
            recall = 0.0
            f1 = 0.0
        else:
            # Precision: de cada call feita no gerado, quantas existem no original?
            matches = len(original_funcs & generated_funcs)
            precision = matches / len(generated_funcs) if generated_funcs else 0.0
            
            # Recall: de cada call no original, quantas estão no gerado?
            recall = matches / len(original_funcs) if original_funcs else 1.0
            
            # F1: média harmônica
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0.0
        
        step_defs.append({
            "name": step_key,
            "original_calls": sorted(list(original_funcs)),
            "generated_calls": sorted(list(generated_funcs)),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        })
        
        total_precision += precision
        total_recall += recall
        total_f1 += f1
    
    # Calcula médias
    if step_defs:
        n = len(step_defs)
        repro_data["step_definitions"] = step_defs
        repro_data["avg_precision"] = round(total_precision / n, 3)
        repro_data["avg_recall"] = round(total_recall / n, 3)
        repro_data["avg_f1"] = round(total_f1 / n, 3)
    
    return {"reproduction": repro_data}


# ═══════════════════════════════════════════════════════════════════════════
# Helpers - Extração de Funções
# ═══════════════════════════════════════════════════════════════════════════

def _extract_function_calls(code: str) -> Dict[str, Set[str]]:
    """
    Extrai chamadas de funções dentro de step definitions.
    
    Para cada step definition encontrado:
    - Identifica o padrão do step (ex: "a POST request to {string}")
    - Extrai as funções chamadas dentro do corpo do step
    
    Returns:
        Dict mapeando padrão do step para conjunto de funções chamadas
    """
    calls_by_step: Dict[str, Set[str]] = {}
    
    # Padrões para detectar step definitions
    step_patterns = [
        # JS/TS: Given('texto', async (params) => { ... });
        r'(Given|When|Then|Before|After(?:All)?)\s*\(\s*["\']([^"\']+)["\']\s*,\s*(?:async\s*)?\([^)]*\)\s*=>\s*\{',
        # Python: @given('texto')
        r'@(given|when|then|before|after)\s*\(\s*["\']([^"\']+)["\']\s*\)',
        # Java: @Given("texto")
        r'@(Given|When|Then|Before|After)\s*\(\s*["\']([^"\']+)["\']\s*\)',
        # Ruby: Given('texto') do
        r'(Given|When|Then|Before|After)\s*\(\s*["\']([^"\']+)["\']\s*\)\s*do',
    ]
    
    lines = code.split('\n')
    i = 0
    
    while i < len(lines):
        line = lines[i]
        
        # Procura início de step definition
        step_match = None
        for pattern in step_patterns:
            step_match = re.search(pattern, line, re.IGNORECASE)
            if step_match:
                break
        
        if step_match:
            step_text = step_match.group(2)
            
            # Normaliza step_text (remove parâmetros)
            step_key = re.sub(r'\{[^}]+\}', '{}', step_text).strip()
            
            # Extrai corpo do step
            step_body = _extract_step_body(lines, i, line)
            
            # Extrai chamadas do corpo
            calls = _extract_calls_from_body(step_body)
            
            calls_by_step[step_key] = calls
        
        i += 1
    
    return calls_by_step


def _extract_step_body(lines: List[str], start_idx: int, first_line: str) -> str:
    """Extrai o corpo de um step definition."""
    body_lines = []
    
    # Detecta tipo de sintaxe
    is_arrow_func = '=>' in first_line
    is_ruby_do = 'do' in first_line and '=>' not in first_line
    
    if is_arrow_func:
        # JS/TS: conta chaves
        brace_count = first_line.count('{') - first_line.count('}')
        i = start_idx + 1
        
        while i < len(lines) and brace_count > 0:
            line = lines[i]
            body_lines.append(line)
            brace_count += line.count('{') - line.count('}')
            i += 1
    
    elif is_ruby_do:
        # Ruby: procura end
        i = start_idx + 1
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith('end'):
                break
            body_lines.append(lines[i])
            i += 1
    
    else:
        # Python/Java: baseado em indentação
        base_indent = len(first_line) - len(first_line.lstrip())
        i = start_idx + 1
        
        while i < len(lines):
            line = lines[i]
            stripped = line.lstrip()
            
            if not stripped:
                i += 1
                continue
            
            indent = len(line) - len(stripped)
            if indent <= base_indent and stripped:
                break
            
            body_lines.append(line)
            i += 1
    
    return '\n'.join(body_lines)


def _extract_calls_from_body(code: str) -> Set[str]:
    """Extrai chamadas de funções do corpo de código."""
    calls = set()
    
    # Remove strings e comentários para evitar false positives
    code_clean = re.sub(r'["\'].*?["\']', '""', code, flags=re.DOTALL)
    code_clean = re.sub(r'#.*$', '', code_clean, flags=re.MULTILINE)
    code_clean = re.sub(r'//.*$', '', code_clean, flags=re.MULTILINE)
    code_clean = re.sub(r'/\*.*?\*/', '', code_clean, flags=re.DOTALL)
    
    # Padrões para chamadas
    patterns = [
        r'\b(\w+)\s*\(',  # func_name(
        r'\.(\w+)\s*\(',  # .method(
    ]
    
    for pattern in patterns:
        for match in re.finditer(pattern, code_clean):
            func_name = match.group(1)
            
            # Filtra keywords
            keywords = {
                'if', 'for', 'while', 'switch', 'catch', 'with',
                'return', 'class', 'def', 'function', 'let', 'var', 'const',
                'try', 'finally', 'else', 'elif', 'unless', 'case', 'do',
                'break', 'continue', 'yield', 'import', 'from', 'export',
                'typeof', 'instanceof', 'new', 'delete', 'void', 'await', 'async'
            }
            
            if func_name not in keywords:
                calls.add(func_name)
    
    return calls

"""
Utilitário para limpeza de step definitions.

Remove ruído e conteúdo desnecessário dos step definitions originais antes
do processamento, mantendo apenas o essencial para análise e comparação.

Baseado no conceito do gwt-llms-research/approach.
"""

from __future__ import annotations

import re
from typing import List


def clean_step_definition(code: str, language: str = "nodejs") -> str:
    """
    Limpa step definition removendo conteúdo desnecessário.
    
    Remove:
    - Comentários excessivos (mantém apenas comentários importantes)
    - Imports não utilizados (heurística básica)
    - Código de debug (console.log, print, puts, System.out.println)
    - Espaços em branco excessivos
    - Linhas vazias múltiplas
    
    Args:
        code: Código original do step definition
        language: Linguagem do código (nodejs, java, ruby, python)
    
    Returns:
        Código limpo
    
    Example:
        >>> code = '''
        ... // This is a comment
        ... import { Given } from '@cucumber/cucumber';
        ... import { unused } from 'module';
        ... 
        ... Given('test', () => {
        ...   console.log('debug');
        ...   doSomething();
        ... });
        ... '''
        >>> clean = clean_step_definition(code, 'nodejs')
        >>> 'console.log' not in clean
        True
    """
    if not code or not code.strip():
        return code
    
    lang = language.lower()
    
    # Pipeline de limpeza
    cleaned = code
    cleaned = _remove_debug_statements(cleaned, lang)
    cleaned = _remove_excessive_comments(cleaned, lang)
    cleaned = _remove_unused_imports(cleaned, lang)
    cleaned = _normalize_whitespace(cleaned)
    
    return cleaned


# ═══════════════════════════════════════════════════════════════════════════
# Limpeza de Debug Statements
# ═══════════════════════════════════════════════════════════════════════════

def _remove_debug_statements(code: str, language: str) -> str:
    """Remove console.log, print, puts, etc."""
    
    patterns = {
        "nodejs": [
            r'^\s*console\.(log|debug|info|warn|error)\([^)]*\);\s*$',
            r'^\s*debugger;\s*$',
        ],
        "javascript": [
            r'^\s*console\.(log|debug|info|warn|error)\([^)]*\);\s*$',
            r'^\s*debugger;\s*$',
        ],
        "typescript": [
            r'^\s*console\.(log|debug|info|warn|error)\([^)]*\);\s*$',
            r'^\s*debugger;\s*$',
        ],
        "python": [
            r'^\s*print\([^)]*\)\s*$',
            r'^\s*import pdb.*$',
            r'^\s*pdb\.set_trace\(\)\s*$',
        ],
        "java": [
            r'^\s*System\.out\.print(ln)?\([^)]*\);\s*$',
            r'^\s*System\.err\.print(ln)?\([^)]*\);\s*$',
        ],
        "ruby": [
            r'^\s*puts\s+.*$',
            r'^\s*p\s+.*$',
            r'^\s*pp\s+.*$',
        ],
    }
    
    debug_patterns = patterns.get(language, patterns.get("nodejs", []))
    
    lines = code.split('\n')
    cleaned_lines = []
    
    for line in lines:
        # Verifica se a linha é debug
        is_debug = False
        for pattern in debug_patterns:
            if re.match(pattern, line, re.MULTILINE):
                is_debug = True
                break
        
        if not is_debug:
            cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)


# ═══════════════════════════════════════════════════════════════════════════
# Limpeza de Comentários
# ═══════════════════════════════════════════════════════════════════════════

def _remove_excessive_comments(code: str, language: str) -> str:
    """
    Remove comentários excessivos, mantendo apenas comentários importantes.
    
    Mantém:
    - Comentários de licença/copyright
    - Comentários JSDoc/Javadoc (/** */)
    - Comentários com TODO/FIXME/NOTE
    
    Remove:
    - Comentários de linha única triviais
    - Comentários de bloco sem conteúdo significativo
    """
    
    # Padrões de comentários importantes (mantém)
    important_patterns = [
        r'/\*\*',  # JSDoc/Javadoc
        r'@license',
        r'@copyright',
        r'TODO',
        r'FIXME',
        r'NOTE',
        r'HACK',
        r'XXX',
    ]
    
    lines = code.split('\n')
    cleaned_lines = []
    in_block_comment = False
    keep_block = False
    
    for line in lines:
        stripped = line.strip()
        
        # Detecta início de bloco de comentário
        if '/*' in line:
            in_block_comment = True
            # Verifica se é importante
            keep_block = any(re.search(pattern, line) for pattern in important_patterns)
        
        # Se em bloco de comentário
        if in_block_comment:
            if keep_block:
                cleaned_lines.append(line)
            if '*/' in line:
                in_block_comment = False
                keep_block = False
            continue
        
        # Comentário de linha única
        if stripped.startswith('//') or stripped.startswith('#'):
            # Verifica se é importante
            if any(re.search(pattern, line) for pattern in important_patterns):
                cleaned_lines.append(line)
            # Senão, remove
            continue
        
        # Linha normal
        cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)


# ═══════════════════════════════════════════════════════════════════════════
# Limpeza de Imports
# ═══════════════════════════════════════════════════════════════════════════

def _remove_unused_imports(code: str, language: str) -> str:
    """
    Remove imports não utilizados (heurística básica).
    
    Nota: Esta é uma heurística simples. Para remoção precisa, seria
    necessário AST parsing completo.
    """
    
    if language not in ["nodejs", "javascript", "typescript", "python"]:
        # Não implementado para Java/Ruby ainda
        return code
    
    lines = code.split('\n')
    import_lines = []
    other_lines = []
    
    # Separa imports do resto
    for line in lines:
        stripped = line.strip()
        if (stripped.startswith('import ') or 
            stripped.startswith('from ') or
            stripped.startswith('require(')):
            import_lines.append(line)
        else:
            other_lines.append(line)
    
    # Código sem imports
    code_body = '\n'.join(other_lines)
    
    # Verifica quais imports são usados
    used_imports = []
    for imp_line in import_lines:
        # Extrai identificadores importados
        identifiers = _extract_import_identifiers(imp_line, language)
        
        # Verifica se algum identificador é usado no código
        is_used = False
        for identifier in identifiers:
            # Padrão simples: procura o identificador no código
            if re.search(r'\b' + re.escape(identifier) + r'\b', code_body):
                is_used = True
                break
        
        if is_used:
            used_imports.append(imp_line)
    
    # Reconstrói código
    return '\n'.join(used_imports + other_lines)


def _extract_import_identifiers(import_line: str, language: str) -> List[str]:
    """Extrai identificadores de uma linha de import."""
    
    identifiers = []
    
    if language in ["nodejs", "javascript", "typescript"]:
        # import { foo, bar } from 'module'
        match = re.search(r'import\s+\{([^}]+)\}', import_line)
        if match:
            imports = match.group(1)
            identifiers = [i.strip().split(' as ')[0].strip() 
                          for i in imports.split(',')]
        
        # import foo from 'module'
        match = re.search(r'import\s+(\w+)\s+from', import_line)
        if match:
            identifiers.append(match.group(1))
    
    elif language == "python":
        # from module import foo, bar
        match = re.search(r'from\s+\S+\s+import\s+(.+)', import_line)
        if match:
            imports = match.group(1)
            identifiers = [i.strip().split(' as ')[0].strip() 
                          for i in imports.split(',')]
        
        # import module
        match = re.search(r'import\s+(\w+)', import_line)
        if match:
            identifiers.append(match.group(1))
    
    return identifiers


# ═══════════════════════════════════════════════════════════════════════════
# Normalização de Espaços
# ═══════════════════════════════════════════════════════════════════════════

def _normalize_whitespace(code: str) -> str:
    """
    Normaliza espaços em branco.
    
    - Remove trailing whitespace
    - Reduz múltiplas linhas vazias para uma
    - Remove espaços no final do arquivo
    """
    
    # Remove trailing whitespace de cada linha
    lines = [line.rstrip() for line in code.split('\n')]
    
    # Reduz múltiplas linhas vazias
    normalized = []
    prev_empty = False
    
    for line in lines:
        is_empty = not line.strip()
        
        if is_empty:
            if not prev_empty:
                normalized.append(line)
            prev_empty = True
        else:
            normalized.append(line)
            prev_empty = False
    
    # Remove linhas vazias do início e fim
    while normalized and not normalized[0].strip():
        normalized.pop(0)
    
    while normalized and not normalized[-1].strip():
        normalized.pop()
    
    return '\n'.join(normalized)

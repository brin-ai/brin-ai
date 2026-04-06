"""Extração de código puro de respostas LLM."""

from __future__ import annotations

import json
import re


def extract_code(text: str) -> str:
    """
    Extrai código puro de uma resposta do modelo. Trata:
    1. Blocos markdown:  ```lang\\n...\\n```
    2. JSON tool call:   {"name": "...", "arguments": {"content": "..."}}
    3. Texto livre:      remove marcadores markdown residuais
    """
    if not text or not text.strip():
        return ""
    
    # 1. Bloco markdown
    m = re.search(r"```(?:\w+)?\n?([\s\S]+?)```", text)
    if m:
        return m.group(1).strip()

    # 2. JSON tool call completo
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            args = obj.get("arguments") or obj.get("input") or {}
            content = args.get("content")
            if content:
                return content.strip()
        except json.JSONDecodeError:
            pass

    # 3. JSON tool call parcial (regex)
    json_m = re.search(r'"arguments"\s*:\s*\{[^{}]*"content"\s*:\s*"([\s\S]*?)"[^{}]*\}', text)
    if json_m:
        try:
            return json_m.group(1).encode().decode("unicode_escape").strip()
        except Exception:
            pass

    # 4. Texto livre — remove delimitadores markdown residuais
    # Também remove linhas que parecem ser explicações em português/inglês
    lines = text.splitlines()
    code_lines = []
    for line in lines:
        # Pula linhas de markdown
        if line.strip().startswith("```"):
            continue
        # Pula linhas que parecem ser texto explicativo (não código)
        # Verifica se a linha tem características de código (imports, keywords, etc)
        stripped_line = line.strip().lower()
        if any(kw in stripped_line for kw in [
            "aqui está", "here is", "código", "code", "correc", "fornec",
            "aplicad", "applied", "resolver", "resolve", "erro", "error"
        ]) and not any(code_kw in stripped_line for code_kw in [
            "import", "const", "let", "var", "function", "class", "def",
            "public", "private", "given", "when", "then", "describe", "it",
            "{", "}", "(", ")", ";"
        ]):
            continue
        code_lines.append(line)
    
    result = "\n".join(code_lines).strip()
    
    # Se o resultado ainda parece ser texto ao invés de código, retorna vazio
    # para forçar regeneração
    if result and len(result) < 150:
        # Verifica se tem keywords de código válidos
        has_valid_keywords = any(kw in result.lower() for kw in [
            "import", "const", "require", "function", "given", "when", "then", 
            "class", "def", "public", "private", "package"
        ])
        
        # Verifica se tem palavras em português que indicam texto
        has_portuguese = any(word in result.lower() for word in [
            "fornec", "aqui", "código", "está", "correc", "aplica", "para", "resolver"
        ])
        
        # Verifica se tem estrutura de código (parênteses, chaves, etc)
        has_code_structure = any(char in result for char in ["{", "}", "(", ")", ";", "=>"])
        
        # Se tem português OU não tem estrutura de código, retorna vazio
        if has_portuguese or not (has_valid_keywords and has_code_structure):
            return ""
    
    return result

"""Extração robusta de código puro de respostas LLM."""

from __future__ import annotations

import json
import re


CODE_START_MARKER = "<BEGIN_CODE>"
CODE_END_MARKER = "<END_CODE>"
_CODE_MARKER_RE = re.compile(r"<\s*/?\s*(BEGIN_CODE|END_CODE)\s*>", re.IGNORECASE)
_CODE_START_RE = re.compile(r"<\s*/?\s*BEGIN_CODE\s*>", re.IGNORECASE)
_CODE_END_RE = re.compile(r"<\s*/?\s*END_CODE\s*>", re.IGNORECASE)


def _strip_code_markers(text: str) -> str:
    return _CODE_MARKER_RE.sub("", text or "")


def sanitize_code_artifacts(text: str) -> str:
    """Remove marcadores/fences acidentais antes de persistir código."""
    if not text:
        return ""

    normalized = _strip_code_markers(text)
    lines = normalized.replace("\r\n", "\n").split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if _CODE_MARKER_RE.fullmatch(stripped):
            continue
        if stripped.startswith("```"):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def contains_generation_artifacts(text: str) -> bool:
    """Detecta artefatos de formatação que não devem ir para arquivo final."""
    if not text:
        return False
    return (
        bool(_CODE_MARKER_RE.search(text))
        or "```" in text
    )


def is_conversational_response(text: str) -> bool:
    """Detecta respostas explicativas em vez de código executável."""
    if not text or not text.strip():
        return True

    stripped = text.strip().lower()
    conversational_markers = [
        "aqui está",
        "here is",
        "vou te mostrar",
        "i can help",
        "i can generate",
        "explicação",
        "explanation",
        "passo a passo",
        "lets fix",
        "i fixed",
        "segue o código",
        "o problema é",
        "the issue is",
    ]
    if any(marker in stripped[:240] for marker in conversational_markers):
        return True

    # Se não tem nenhum indício de sintaxe de código, tende a ser resposta conversacional.
    code_signals = ["{", "}", "(", ")", ";", "import ", "require ", "class ", "def ", "Given", "When", "Then"]
    return not any(signal in text for signal in code_signals)


def _extract_delimited_code(text: str) -> str:
    start_match = _CODE_START_RE.search(text or "")
    if not start_match:
        return ""
    end_match = _CODE_END_RE.search(text, start_match.end())
    if not end_match:
        # Alguns modelos esquecem <END_CODE>; aproveitamos o restante.
        return sanitize_code_artifacts(text[start_match.end():])
    return sanitize_code_artifacts(text[start_match.end():end_match.start()])


def extract_code(text: str) -> str:
    """
    Extrai código puro de uma resposta do modelo. Trata:
    1. Delimitadores explícitos <BEGIN_CODE> ... <END_CODE>
    2. Blocos markdown: ```lang\\n...\\n```
    3. JSON tool call: {"name": "...", "arguments": {"content": "..."}}
    4. Texto livre: remove ruído de markdown/conversação
    """
    if not text or not text.strip():
        return ""

    delimited = _extract_delimited_code(text)
    if delimited:
        return sanitize_code_artifacts(delimited)

    # 2. Bloco markdown
    m = re.search(r"```(?:\w+)?\n?([\s\S]+?)```", text)
    if m:
        return sanitize_code_artifacts(m.group(1))

    # 3. JSON tool call completo
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            args = obj.get("arguments") or obj.get("input") or {}
            content = args.get("content")
            if content:
                return sanitize_code_artifacts(str(content))
        except json.JSONDecodeError:
            pass

    # 4. JSON tool call parcial (regex)
    json_m = re.search(r'"arguments"\s*:\s*\{[^{}]*"content"\s*:\s*"([\s\S]*?)"[^{}]*\}', text)
    if json_m:
        try:
            parsed = json_m.group(1).encode().decode("unicode_escape")
            return sanitize_code_artifacts(parsed)
        except Exception:
            pass

    # 5. Texto livre — remove delimitadores markdown residuais e linhas puramente explicativas
    lines = text.splitlines()
    code_lines = []
    for line in lines:
        line_stripped = line.strip()
        if line_stripped.startswith("```"):
            continue
        lower = line_stripped.lower()
        if (
            lower
            and any(k in lower for k in ["explanation", "explicação", "here is", "aqui está", "summary", "resumo"])
            and not any(sym in line for sym in ["{", "}", "(", ")", ";", "=>", "import", "require", "Given", "When", "Then"])
        ):
            continue
        code_lines.append(line)

    result = sanitize_code_artifacts("\n".join(code_lines))
    if is_conversational_response(result):
        return ""
    return result

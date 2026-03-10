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
    return "\n".join(l for l in text.splitlines() if not l.strip().startswith("```")).strip()

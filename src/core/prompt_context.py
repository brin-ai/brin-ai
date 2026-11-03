"""Helpers puros de higiene de contexto do prompt (sem dependências pesadas).

Extraídos para cá para que a lógica seja testável em qualquer ambiente: o agente de
steps importa `langchain` no topo do módulo (não roda no Windows), então mantemos
estas funções puras — só stdlib — fora dele.

Motivação (auditoria de contaminação): num SUT web (JavaScript/HTML) exercido por
testes Ruby/Java, injetar símbolos de API JS como "Required identifiers to call" e
manter dicas irrelevantes (biblioteca HTTP num cenário só de UI) empurra o modelo
para a linguagem errada. Estas funções decidem o que é pertinente ao ALVO.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Set

# Extensão do sistema-sob-teste → família de linguagem (ts/js/nodejs colapsam numa só).
_EXT_FAMILY = {
    ".ts": "nodejs", ".tsx": "nodejs", ".js": "nodejs", ".jsx": "nodejs",
    ".mjs": "nodejs", ".cjs": "nodejs",
    ".rb": "ruby",
    ".java": "java",
}

# Linguagem-alvo → família.
_LANG_FAMILY = {
    "typescript": "nodejs", "javascript": "nodejs", "nodejs": "nodejs",
    "ts": "nodejs", "js": "nodejs",
    "ruby": "ruby",
    "java": "java",
}

# Sinais de que o cenário exercita HTTP/API (e não apenas UI). Deliberadamente
# específicos para não disparar em features de UI que só mencionam uma URL.
_HTTP_SIGNALS = (
    "request", "response", "status code", "endpoint", "payload",
    "json body", "http request", "rest api", "api endpoint",
    '"get"', '"post"', '"put"', '"delete"', '"patch"',
)


def target_language_family(language: Optional[str]) -> str:
    lang = (language or "").lower()
    return _LANG_FAMILY.get(lang, lang)


def system_code_families(files: Iterable[dict]) -> Set[str]:
    """Famílias de linguagem dos arquivos de system code, pela extensão real do path."""
    families: Set[str] = set()
    for f in files or []:
        if not isinstance(f, dict):
            continue
        path = f.get("path") or f.get("name") or ""
        family = _EXT_FAMILY.get(Path(path).suffix.lower())
        if family:
            families.add(family)
    return families


def system_code_matches_target(files: Iterable[dict], language: Optional[str]) -> bool:
    """True se o system code está na MESMA família da linguagem-alvo.

    Quando nenhuma família pode ser inferida (ex.: só `.html`/`.css`), devolve True —
    não bloqueia, preservando o comportamento anterior. Para um SUT web (`.js`) sob um
    teste Ruby devolve False: os símbolos de API JS não são chamáveis do Ruby, logo não
    devem ser listados como "Required identifiers to call".
    """
    families = system_code_families(files)
    if not families:
        return True
    return target_language_family(language) in families


def feature_uses_http(feature_content: Optional[str]) -> bool:
    """Heurística: o cenário exercita HTTP/API? (senão, a dica de lib HTTP é ruído)."""
    text = (feature_content or "").lower()
    return any(signal in text for signal in _HTTP_SIGNALS)


def format_repo_semantic_block(results, max_chars: int = 1600) -> str:
    """Formata resultados da busca semântica do repo-alvo como bloco de prompt,
    rotulado como fonte AUTORITATIVA (o próprio repo, não um exemplo externo).

    Cada trecho é cercado na extensão REAL do arquivo (nunca rotulado como outra
    linguagem — mesma lição do system_code). Função pura: `results` é uma lista de
    dicts {file, start, end, score, snippet}.
    """
    if not results:
        return ""
    parts = [
        "# 📎 From the TARGET repository itself (semantic search — AUTHORITATIVE source):\n",
        "# Snippets from the real repo under test. PREFER these real APIs/structures; an "
        "example from another project (if present below) is only an approach reference.\n\n",
    ]
    total = sum(len(p) for p in parts)
    added = 0
    for r in results:
        if not isinstance(r, dict):
            continue
        file = r.get("file", "?")
        ext = Path(str(file)).suffix.lstrip(".")
        snippet = r.get("snippet", "")
        block = (
            f"## {file}:{r.get('start', '?')}-{r.get('end', '?')} "
            f"(sim {r.get('score', '?')})\n```{ext}\n{snippet}\n```\n"
        )
        if total + len(block) > max_chars and added > 0:
            break
        parts.append(block)
        total += len(block)
        added += 1
    return "".join(parts) if added else ""

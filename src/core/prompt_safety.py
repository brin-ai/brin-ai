"""Sanitizacao de contexto antes de envia-lo a modelos externos."""

from __future__ import annotations

import re
from typing import Optional


_REDACTED = "[REDACTED]"

_SECRET_PATTERNS = (
    # Authorization: "Bearer <token>" e variantes em logs/configuracoes.
    re.compile(
        r"(?i)(\bBearer\s+)([A-Za-z0-9._~+/=-]{12,})"
    ),
    # JWT sem o prefixo Bearer.
    re.compile(
        r"\b(eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})\b"
    ),
    # Atribuicoes comuns em codigo, YAML, JSON e env-like.
    re.compile(
        r"""(?ix)
        (\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|secret)
        \b["']?\s*[:=]\s*["'])
        ([^"'\r\n]{8,})
        (["'])
        """
    ),
    # Variaveis de ambiente/atribuicoes sem aspas.
    re.compile(
        r"""(?ix)
        (\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|secret)
        \b\s*=\s*)
        ([A-Za-z0-9._~+/=-]{8,})
        """
    ),
)


def redact_sensitive_text(text: Optional[str]) -> str:
    """Remove valores de credenciais preservando a estrutura util do contexto."""

    if not text:
        return ""

    redacted = str(text)
    redacted = _SECRET_PATTERNS[0].sub(
        lambda match: f"{match.group(1)}{_REDACTED}",
        redacted,
    )
    redacted = _SECRET_PATTERNS[1].sub(_REDACTED, redacted)
    redacted = _SECRET_PATTERNS[2].sub(
        lambda match: f"{match.group(1)}{_REDACTED}{match.group(3)}",
        redacted,
    )
    redacted = _SECRET_PATTERNS[3].sub(
        lambda match: f"{match.group(1)}{_REDACTED}",
        redacted,
    )
    return redacted

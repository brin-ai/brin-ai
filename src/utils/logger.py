"""Logger compartilhado do projeto."""

from __future__ import annotations

import logging
from pathlib import Path

log: logging.Logger = logging.getLogger("brin_agent")


def setup_logger(log_path: str) -> logging.Logger:
    """
    Configura o logger global para escrever no terminal e em arquivo.

    Formatos:
      - Arquivo : inclui timestamp → [2026-03-09 00:01:23]  <mensagem>
      - Terminal: sem timestamp   → <mensagem>
    """
    logger = logging.getLogger("brin_agent")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    file_fmt    = logging.Formatter("[%(asctime)s]  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    console_fmt = logging.Formatter("%(message)s")

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(file_fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(console_fmt)
    logger.addHandler(ch)

    return logger

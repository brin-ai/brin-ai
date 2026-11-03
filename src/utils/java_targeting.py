"""Helpers para inferir metadados Java a partir do arquivo alvo."""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def infer_java_package_from_target_file(target_file: str) -> Optional[str]:
    """Infere o package Java esperado a partir do caminho do arquivo alvo."""
    if not target_file:
        return None

    parts = Path(target_file).parts
    java_indexes = [idx for idx, part in enumerate(parts) if part == "java"]
    if not java_indexes:
        return None

    java_index = java_indexes[-1]
    package_parts = [part for part in parts[java_index + 1:-1] if part]
    if not package_parts:
        return None

    return ".".join(package_parts)

"""Docker helpers — execução de containers e prune."""

from __future__ import annotations

import os
import subprocess
from typing import List

from src.utils.cucumber_parser import strip_ansi
from src.utils.logger import log


def run_docker(commands: List[str], cwd: str, timeout: int = 600) -> dict:
    """Executa uma sequência de comandos Docker e retorna output combinado."""
    combined, overall_rc = "", 0
    for cmd in commands:
        log.info(f"    ▶ {cmd}")
        try:
            proc = subprocess.run(
                cmd, shell=True, cwd=cwd, capture_output=True, text=True,
                timeout=timeout,
                env={**os.environ, "COMPOSE_INTERACTIVE_NO_CLI": "1"},
            )
            combined += proc.stdout + "\n" + proc.stderr
            log.info(f"      rc={proc.returncode}")
            if proc.returncode not in (0, 1):
                overall_rc = proc.returncode
        except subprocess.TimeoutExpired:
            combined += f"\n[TIMEOUT {timeout}s]\n"
            overall_rc = -1
        except Exception as e:
            combined += f"\n[ERRO: {e}]\n"
            overall_rc = -2
    return {"returncode": overall_rc, "full_log": strip_ansi(combined)}


def docker_prune() -> None:
    log.info("\n🧹 Docker prune...")
    result = subprocess.run(
        "docker system prune -a --volumes -f",
        shell=True, capture_output=True, text=True,
    )
    if result.returncode != 0:
        log.warning(f"  ⚠️  Prune retornou erro: {result.stderr.strip()[:300]}")
    else:
        log.info("  ✅ Prune concluído.")
        if result.stdout.strip():
            log.info(f"  {result.stdout.strip()[:300]}")

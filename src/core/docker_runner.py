"""Docker helpers — execução de containers e prune."""

from __future__ import annotations

import os
import subprocess
from typing import List

from src.utils.cucumber_parser import strip_ansi
from src.utils.logger import log


def clean_infra_logs(log_text: str) -> str:
    """
    Remove logs de infraestrutura (MongoDB, Redis, MySQL, etc) que poluem a análise.
    
    Mantém apenas logs relevantes para debugging de código/testes.
    """
    # Patterns de logs de infra para filtrar
    INFRA_PATTERNS = [
        # MongoDB
        r'.*mongo.*\{"t":\{"\$date":.*',
        r'.*mongodb.*connection accepted.*',
        r'.*mongodb.*Waiting for connections.*',
        
        # Redis
        r'.*redis.*Ready to accept connections.*',
        r'.*redis.*Background saving.*',
        
        # MySQL/PostgreSQL
        r'.*mysql.*ready for connections.*',
        r'.*postgresql.*database system is ready.*',
        
        # Docker compose
        r'.*Creating network.*',
        r'.*Network.*created.*',
        r'.*Creating volume.*',
        
        # npm/yarn instalação (muito verboso)
        r'.*npm WARN.*',
        r'.*added \d+ packages.*',
        
        # Empty/whitespace lines em excesso
        r'^\s*$',
    ]
    
    import re
    lines = log_text.split('\n')
    filtered_lines = []
    
    for line in lines:
        # Ignorar linhas que matcham patterns de infra
        is_infra = any(re.match(pattern, line, re.IGNORECASE) for pattern in INFRA_PATTERNS)
        if not is_infra and line.strip():  # Manter apenas linhas não-vazias e não-infra
            filtered_lines.append(line)
    
    return '\n'.join(filtered_lines)


def run_docker(commands: List[str], cwd: str, timeout: int = 600) -> dict:
    """Executa uma sequência de comandos Docker e retorna output combinado (limpo de infra logs)."""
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
            if proc.returncode != 0 and overall_rc == 0:
                overall_rc = proc.returncode
        except subprocess.TimeoutExpired:
            combined += f"\n[TIMEOUT {timeout}s]\n"
            overall_rc = -1
        except Exception as e:
            combined += f"\n[ERRO: {e}]\n"
            overall_rc = -2
    
    # Limpar logs de infra antes de retornar
    cleaned_log = clean_infra_logs(strip_ansi(combined))
    return {"returncode": overall_rc, "full_log": cleaned_log}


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

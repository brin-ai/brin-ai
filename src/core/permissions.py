"""
Sistema de correção de permissões para executáveis.

Baseado no gwt-llms-research/approach, corrige permissões de arquivos
executáveis antes da execução Docker para evitar erros "Permission denied".

Executa em dois estágios:
1. Host: antes de iniciar containers (gradlew, mvnw, scripts .sh, .js, .cjs)
2. Container: dentro dos containers em execução (lib/, scripts/)
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional

from src.utils.logger import log


# ═══════════════════════════════════════════════════════════════════════════
# Stage 1: Permissões no HOST (antes do Docker)
# ═══════════════════════════════════════════════════════════════════════════

def fix_permissions_on_host(execution_root: str) -> None:
    """
    Corrige permissões de executáveis no HOST antes da execução Docker.
    
    Alvos:
    - gradlew, ./gradlew, mvnw, ./mvnw (wrappers Java)
    - Scripts .sh em todo o projeto
    - Scripts .js e .cjs em scripts/ e lib/ (importante para ALKiln/Node.js)
    
    Args:
        execution_root: Diretório raiz do snapshot (onde está docker-compose.yml)
    
    Note:
        Usa '|| true' para não falhar se arquivos não existirem.
        Captura output para evitar poluir logs.
    """
    root = Path(execution_root)
    if not root.exists():
        log.warning(f"  ⚠️  Diretório não existe: {execution_root}")
        return
    
    log.debug(f"  🔧 Corrigindo permissões no HOST: {execution_root}")
    
    # Lista de executáveis comuns Java
    executables = ["gradlew", "./gradlew", "mvnw", "./mvnw"]
    
    # Corrige executáveis específicos
    for exe in executables:
        _run_chmod_command(
            f"chmod +x {exe} 2>/dev/null || true",
            cwd=execution_root,
            description=f"chmod {exe}"
        )
    
    # Corrige todos os scripts shell
    _run_chmod_command(
        "find . -name '*.sh' -type f -exec chmod +x {} + 2>/dev/null || true",
        cwd=execution_root,
        description="chmod *.sh"
    )
    
    # Corrige scripts JavaScript em scripts/
    _run_chmod_command(
        "find ./scripts -type f \\( -name '*.js' -o -name '*.cjs' \\) "
        "-exec chmod +x {} + 2>/dev/null || true",
        cwd=execution_root,
        description="chmod scripts/*.js"
    )
    
    # Corrige scripts JavaScript em lib/ (IMPORTANTE para ALKiln)
    _run_chmod_command(
        "find ./lib -type f -name '*.js' -exec chmod +x {} + 2>/dev/null || true",
        cwd=execution_root,
        description="chmod lib/*.js"
    )
    
    log.debug(f"  ✅ Permissões corrigidas no HOST")


# ═══════════════════════════════════════════════════════════════════════════
# Stage 2: Permissões em CONTAINERS (após docker-compose up)
# ═══════════════════════════════════════════════════════════════════════════

def fix_permissions_in_container(execution_root: str) -> None:
    """
    Corrige permissões DENTRO dos containers Docker após docker-compose up.
    
    Útil para arquivos criados durante build/npm install dentro do container
    que podem não ter permissão de execução.
    
    Args:
        execution_root: Diretório raiz do snapshot (onde está docker-compose.yml)
    
    Note:
        Lista containers em execução via docker-compose ps -q
        Executa chmod dentro de cada container
    """
    log.debug(f"  🔧 Corrigindo permissões em CONTAINERS...")
    
    # Lista containers em execução
    result = subprocess.run(
        "docker-compose ps -q",
        shell=True,
        cwd=execution_root,
        capture_output=True,
        text=True,
        timeout=10
    )
    
    if result.returncode != 0:
        log.debug(f"  ⚠️  docker-compose ps falhou (pode não haver containers)")
        return
    
    container_ids = [cid.strip() for cid in result.stdout.strip().split('\n') if cid.strip()]
    
    if not container_ids:
        log.debug(f"  ⚠️  Nenhum container em execução")
        return
    
    log.debug(f"  📦 {len(container_ids)} container(s) encontrado(s)")
    
    # Para cada container, corrige permissões
    for container_id in container_ids:
        # Corrige lib/
        _run_docker_exec_chmod(
            container_id,
            "find ./lib -name '*.js' -exec chmod +x {} + 2>/dev/null || true",
            "lib/*.js"
        )
        
        # Corrige scripts/
        _run_docker_exec_chmod(
            container_id,
            "find ./scripts -name '*.js' -exec chmod +x {} + 2>/dev/null || true",
            "scripts/*.js"
        )
    
    log.debug(f"  ✅ Permissões corrigidas em containers")


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _run_chmod_command(
    command: str,
    cwd: str,
    description: str,
    timeout: int = 30
) -> bool:
    """
    Executa comando chmod e retorna se teve sucesso.
    
    Args:
        command: Comando shell a executar
        cwd: Diretório de trabalho
        description: Descrição para log
        timeout: Timeout em segundos
    
    Returns:
        True se sucesso, False caso contrário
    """
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout
        )
        # returncode pode ser 0 (sucesso) ou 1 (nada encontrado, mas sem erro)
        # devido ao '|| true' no comando
        return True
    except subprocess.TimeoutExpired:
        log.warning(f"  ⚠️  Timeout ao executar: {description}")
        return False
    except Exception as e:
        log.debug(f"  ⚠️  Erro ao executar {description}: {e}")
        return False


def _run_docker_exec_chmod(
    container_id: str,
    chmod_command: str,
    description: str
) -> bool:
    """
    Executa chmod dentro de um container Docker.
    
    Args:
        container_id: ID do container
        chmod_command: Comando chmod a executar
        description: Descrição para log
    
    Returns:
        True se sucesso, False caso contrário
    """
    full_cmd = (
        f"docker exec {container_id} sh -c '{chmod_command}' "
        f"2>/dev/null || true"
    )
    
    try:
        subprocess.run(
            full_cmd,
            shell=True,
            capture_output=True,
            timeout=30
        )
        return True
    except Exception as e:
        log.debug(f"  ⚠️  Erro ao executar docker exec ({description}): {e}")
        return False


# ═══════════════════════════════════════════════════════════════════════════
# Utilitário: aplica ambos os estágios
# ═══════════════════════════════════════════════════════════════════════════

def fix_all_permissions(
    execution_root: str,
    fix_containers: bool = False
) -> None:
    """
    Aplica correção de permissões completa.
    
    Args:
        execution_root: Diretório raiz do snapshot
        fix_containers: Se True, também corrige dentro de containers
    
    Example:
        >>> fix_all_permissions("/path/to/snapshot")
        >>> # Após docker-compose up:
        >>> fix_all_permissions("/path/to/snapshot", fix_containers=True)
    """
    fix_permissions_on_host(execution_root)
    
    if fix_containers:
        fix_permissions_in_container(execution_root)

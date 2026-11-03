"""Docker helpers — execução de containers e cleanup entre snapshots."""

from __future__ import annotations

import email.utils
import math
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence

from src.utils.cucumber_parser import strip_ansi
from src.utils.logger import log


RAG_REDIS_CONTAINER_NAME = "brin-ai-redis-rag"
DEFAULT_PRESERVED_CONTAINERS = (RAG_REDIS_CONTAINER_NAME,)
DOCKER_HUB_PULL_RATE_LIMIT_WAIT_SECONDS = 6 * 60 * 60

_RETRY_AFTER_RE = re.compile(r"\bretry-after\s*[:=]\s*(.+)", re.IGNORECASE)
_RATELIMIT_WINDOW_RE = re.compile(
    r"\bratelimit-(?:limit|remaining)\s*[:=]\s*[^;\n]*;\s*w\s*=\s*(\d+)",
    re.IGNORECASE,
)
_DURATION_AT_START_RE = re.compile(
    r"^\s*(?P<value>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>µs|us|ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)?\b",
    re.IGNORECASE,
)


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
    
    lines = log_text.split('\n')
    filtered_lines = []
    
    for line in lines:
        # Ignorar linhas que matcham patterns de infra
        is_infra = any(re.match(pattern, line, re.IGNORECASE) for pattern in INFRA_PATTERNS)
        if not is_infra and line.strip():  # Manter apenas linhas não-vazias e não-infra
            filtered_lines.append(line)
    
    return '\n'.join(filtered_lines)


def _is_docker_hub_pull_rate_limit(log_text: str) -> bool:
    lower = (log_text or "").lower()
    if "pull rate limit" not in lower:
        return False
    return (
        "toomanyrequests" in lower
        or "you have reached your pull rate limit" in lower
        or "you have reached your unauthenticated pull rate limit" in lower
        or "docker.com/increase-rate-limit" in lower
        or "docker.com/increase-rate-limits" in lower
    )


def _duration_seconds(value: float, unit: str | None) -> float:
    normalized = (unit or "s").lower()
    if normalized in ("µs", "us"):
        return value / 1_000_000
    if normalized == "ms":
        return value / 1_000
    if normalized in ("s", "sec", "secs", "second", "seconds"):
        return value
    if normalized in ("m", "min", "mins", "minute", "minutes"):
        return value * 60
    if normalized in ("h", "hr", "hrs", "hour", "hours"):
        return value * 60 * 60
    return value


def _parse_retry_after_seconds(raw_value: str) -> Optional[int]:
    value = (raw_value or "").strip().strip("'\"`")
    if not value:
        return None

    try:
        retry_at = email.utils.parsedate_to_datetime(value)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        delta = (retry_at - datetime.now(timezone.utc)).total_seconds()
        return max(0, math.ceil(delta))
    except Exception:
        pass

    duration_match = _DURATION_AT_START_RE.search(value)
    if not duration_match:
        return None

    seconds = _duration_seconds(
        float(duration_match.group("value")),
        duration_match.group("unit"),
    )
    return max(0, math.ceil(seconds))


def _docker_hub_pull_rate_limit_wait_seconds(log_text: str) -> int:
    for line in (log_text or "").splitlines():
        retry_match = _RETRY_AFTER_RE.search(line)
        if retry_match:
            retry_seconds = _parse_retry_after_seconds(retry_match.group(1))
            if retry_seconds is not None:
                return max(1, retry_seconds)

    windows = [
        int(match.group(1))
        for match in _RATELIMIT_WINDOW_RE.finditer(log_text or "")
        if match.group(1).isdigit()
    ]
    if windows:
        return max(1, max(windows))

    return DOCKER_HUB_PULL_RATE_LIMIT_WAIT_SECONDS


def run_docker(commands: List[str], cwd: str, timeout: int = 600) -> dict:
    """Executa uma sequência de comandos Docker e retorna output combinado (limpo de infra logs)."""
    combined, overall_rc = "", 0
    for cmd in commands:
        log.info(f"    ▶ {cmd}")
        while True:
            try:
                proc = subprocess.run(
                    cmd, shell=True, cwd=cwd, capture_output=True, text=True,
                    timeout=timeout,
                    env={**os.environ, "COMPOSE_INTERACTIVE_NO_CLI": "1"},
                )
                command_output = proc.stdout + "\n" + proc.stderr
                combined += command_output
                log.info(f"      rc={proc.returncode}")

                if proc.returncode != 0 and _is_docker_hub_pull_rate_limit(command_output):
                    wait_seconds = _docker_hub_pull_rate_limit_wait_seconds(command_output)
                    log.warning(
                        "      Docker Hub pull rate limit atingido; aguardando "
                        f"{wait_seconds}s antes de repetir o mesmo comando."
                    )
                    combined += (
                        "\n[DOCKER_HUB_PULL_RATE_LIMIT] "
                        f"aguardou {wait_seconds}s antes de repetir o mesmo comando\n"
                    )
                    time.sleep(wait_seconds)
                    continue

                if proc.returncode != 0 and overall_rc == 0:
                    overall_rc = proc.returncode
                break
            except subprocess.TimeoutExpired:
                combined += f"\n[TIMEOUT {timeout}s]\n"
                overall_rc = -1
                break
            except Exception as e:
                combined += f"\n[ERRO: {e}]\n"
                overall_rc = -2
                break
    
    # Limpar logs de infra antes de retornar
    cleaned_log = clean_infra_logs(strip_ansi(combined))
    return {"returncode": overall_rc, "full_log": cleaned_log}


def _dedupe_container_names(names: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for raw_name in names:
        name = (raw_name or "").strip()
        if not name or name.startswith("#") or name in seen:
            continue
        seen.add(name)
        deduped.append(name)
    return deduped


def _get_preserve_containers(extra: Optional[Sequence[str]] = None) -> list[str]:
    """Containers que nunca devem ser removidos pelo cleanup de snapshot."""
    names: list[str] = list(DEFAULT_PRESERVED_CONTAINERS)

    env_preserve = os.environ.get("PRESERVE_DOCKER_CONTAINERS", "")
    if env_preserve:
        names.extend(part.strip() for part in env_preserve.split(","))

    preserve_file = Path(__file__).resolve().parents[2] / ".preserve-containers"
    if preserve_file.exists():
        try:
            for line in preserve_file.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    names.append(stripped)
        except Exception as exc:
            log.warning(f"  ⚠️  Erro ao ler .preserve-containers: {exc}")

    if extra:
        names.extend(extra)

    return _dedupe_container_names(names)


def _container_should_be_preserved(container_name: str, preserve_containers: Sequence[str]) -> bool:
    normalized_name = (container_name or "").strip()
    if not normalized_name:
        return False

    for raw_preserved in preserve_containers:
        preserved = (raw_preserved or "").strip()
        if not preserved:
            continue
        if preserved.endswith("*"):
            prefix = preserved[:-1]
            if prefix and normalized_name.startswith(prefix):
                return True
        elif normalized_name == preserved:
            return True
    return False


def _command_tail(text: str, limit: int = 1000) -> str:
    return (text or "")[-limit:]


def docker_snapshot_cleanup(preserve_containers: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """
    Remove vestígios Docker deixados por um snapshot, preservando o Redis do RAG.

    O `docker system prune` isolado não para containers ativos; por isso o cleanup
    primeiro força a remoção de todos os containers não preservados e depois limpa
    networks, imagens, volumes e builder cache órfãos.
    """
    preserved = _get_preserve_containers(preserve_containers)
    results: list[dict[str, Any]] = []
    removed_containers: list[str] = []
    preserved_seen: list[str] = []
    overall_success = True

    log.info("\n🧹 Docker cleanup de snapshot...")
    log.info(f"  🛡️  Preservando container(s): {', '.join(preserved)}")

    def _record_command(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        try:
            proc = subprocess.run(
                list(command),
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception as exc:
            proc = subprocess.CompletedProcess(
                args=list(command),
                returncode=-1,
                stdout="",
                stderr=str(exc),
            )
        results.append({
            "command": " ".join(command),
            "return_code": proc.returncode,
            "stdout": _command_tail(proc.stdout),
            "stderr": _command_tail(proc.stderr),
        })
        return proc

    list_proc = _record_command([
        "docker",
        "ps",
        "-a",
        "--format",
        "{{.ID}}\t{{.Names}}\t{{.State}}",
    ])

    if list_proc.returncode != 0:
        overall_success = False
    elif list_proc.stdout.strip():
        containers_to_remove: list[tuple[str, str, str]] = []
        for raw_line in list_proc.stdout.strip().splitlines():
            parts = raw_line.split("\t", 2)
            if len(parts) < 2:
                continue
            container_id = parts[0].strip()
            container_name = parts[1].strip()
            container_state = parts[2].strip() if len(parts) > 2 else "unknown"
            if _container_should_be_preserved(container_name, preserved):
                preserved_seen.append(f"{container_name} ({container_state})")
                continue
            containers_to_remove.append((container_id, container_name, container_state))

        if containers_to_remove:
            log.info(
                f"  🧨 Removendo {len(containers_to_remove)} container(s) Docker não preservado(s)"
            )
            for container_id, container_name, container_state in containers_to_remove:
                rm_proc = _record_command(["docker", "rm", "-f", container_id])
                if rm_proc.returncode == 0:
                    removed_containers.append(f"{container_name} ({container_state})")
                else:
                    overall_success = False
                    log.warning(
                        f"  ⚠️  Falha ao remover container {container_name} "
                        f"({container_state}): {(rm_proc.stderr or '').strip()[:300]}"
                    )
        else:
            log.info("  ✅ Nenhum container não preservado para remover.")
    else:
        log.info("  ✅ Nenhum container Docker encontrado.")

    if preserved_seen:
        log.info(f"  🛡️  Preservados: {', '.join(sorted(preserved_seen))}")

    maintenance_commands = [
        ["docker", "network", "prune", "-f"],
        ["docker", "image", "prune", "-f", "-a"],
        ["docker", "volume", "prune", "-f"],
        ["docker", "builder", "prune", "-f"],
    ]
    for command in maintenance_commands:
        proc = _record_command(command)
        if proc.returncode != 0:
            overall_success = False

    stdout_tail = "\n".join(r["stdout"] for r in results if r.get("stdout"))
    stderr_tail = "\n".join(r["stderr"] for r in results if r.get("stderr"))
    cleanup_result = {
        "command": "aggressive docker snapshot cleanup",
        "preserved_containers": preserved,
        "removed_containers": removed_containers,
        "return_code": 0 if overall_success else 1,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
        "success": overall_success,
        "details": results,
    }

    if overall_success:
        log.info("  ✅ Cleanup Docker concluído.")
    else:
        log.warning(f"  ⚠️  Cleanup Docker retornou erro: {stderr_tail.strip()[:300]}")
    return cleanup_result


def docker_prune() -> dict[str, Any]:
    """Compatibilidade: executa o cleanup agressivo usado após cada snapshot."""
    return docker_snapshot_cleanup()

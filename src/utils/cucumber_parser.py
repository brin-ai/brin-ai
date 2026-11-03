"""Parse de métricas do output Cucumber/Docker."""

from __future__ import annotations

import re
from typing import Optional

_ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

_CUCUMBER_SCENARIO_RE = re.compile(
    r"(?:(\d+)\s+)?scenarios?\s*\(([^)]+)\)", re.IGNORECASE
)
_CUCUMBER_STEPS_RE = re.compile(
    r"(?:(\d+)\s+)?steps?\s*\(([^)]+)\)", re.IGNORECASE
)
_CUCUMBER_TIME_RE = re.compile(
    r"(\d+m[\d.]+s)\s*(?:\(executing steps:\s*([\d.]+m[\d.]+s)\))?"
)
_CUCUMBER_STATUS_ITEM_RE = re.compile(r"(\d+)\s+([\w]+)")
_SUMMARY_BLOCK_RE = re.compile(
    r"CUCUMBER TEST SUMMARY|SUMMARY CONSOLIDADO GERAL|Resumo Cucumber",
    re.IGNORECASE,
)

_FAIL_MARKERS = [
    "failing scenarios",
    "compilation error",
    "syntaxerror",
    "referenceerror",           # BeforeAll/AfterAll/Given/etc. not defined
    "is not defined",           # variante: "X is not defined"
    "compilefailed",
    "build failed",
    "loaderror",
    "undefined method",
    "nomethoderror",
    "compile error",
    "cannot find module",
    "error ts",
    "exited with code 1",       # container Docker saiu com erro
    "exited with code 2",
    "process exited with code",
]

_CUCUMBER_PASSED_RE = re.compile(
    r"\d+ scenarios? \(([1-9]\d* passed(?:, \d+ skipped)?)\)", re.IGNORECASE
)
_CUCUMBER_FAILED_RE = re.compile(
    r"\d+ scenarios? \(.*[1-9]\d* failed.*\)", re.IGNORECASE
)
_CUCUMBER_UNDEFINED_RE = re.compile(
    r"\d+ scenarios? \(.*[1-9]\d* undefined.*\)", re.IGNORECASE
)
_CUCUMBER_BLOCKING_STATUSES = ("failed", "undefined", "pending", "ambiguous")


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _parse_status_breakdown(raw: str) -> dict:
    result = {}
    for m in _CUCUMBER_STATUS_ITEM_RE.finditer(raw):
        result[m.group(2)] = int(m.group(1))
    return result


def _merge_metrics(base: dict, new: dict) -> dict:
    merged = dict(base)
    for k, v in new.items():
        merged[k] = merged.get(k, 0) + v
    return merged


def _strip_container_prefix(line: str) -> str:
    return re.sub(r"^[^\|]+\|\s*", "", line).strip()


def _collapse_multiline(lines: list) -> list:
    result = []
    i = 0
    while i < len(lines):
        clean = _strip_container_prefix(lines[i])
        if re.fullmatch(r"\d+", clean) and i + 1 < len(lines):
            nxt = _strip_container_prefix(lines[i + 1])
            if re.match(r"(scenarios?|steps?)\s*\(", nxt, re.IGNORECASE):
                lines[i + 1] = clean + " " + lines[i + 1]
                i += 1
                continue
        if re.search(r"(scenarios?|steps?)\s*\(", clean, re.IGNORECASE) and ")" not in clean:
            parts = [clean]
            i += 1
            while i < len(lines):
                nxt = _strip_container_prefix(lines[i])
                parts.append(nxt)
                i += 1
                if ")" in nxt:
                    break
            result.append(" ".join(parts))
            continue
        result.append(lines[i])
        i += 1
    return result


def parse_cucumber_output(output: str) -> dict:
    output = strip_ansi(output)
    metrics: dict = {
        "scenarios": {},
        "steps": {},
        "duration": None,
        "executing_steps_duration": None,
        "raw_summary": [],
        "blocks_found": 0,
    }

    lines = output.splitlines()

    summary_start = None
    for i, line in enumerate(lines):
        if _SUMMARY_BLOCK_RE.search(_strip_container_prefix(line)):
            summary_start = i
    if summary_start is not None:
        lines = lines[summary_start:]

    lines = _collapse_multiline(lines)

    for line in lines:
        clean = _strip_container_prefix(line)

        m = _CUCUMBER_SCENARIO_RE.search(clean)
        if m:
            breakdown = _parse_status_breakdown(m.group(2))
            if breakdown:
                count = int(m.group(1)) if m.group(1) else sum(breakdown.values())
                breakdown["total"] = count
                metrics["scenarios"] = _merge_metrics(metrics["scenarios"], breakdown)
                metrics["raw_summary"].append(clean)
                metrics["blocks_found"] += 1
            continue

        m = _CUCUMBER_STEPS_RE.search(clean)
        if m:
            breakdown = _parse_status_breakdown(m.group(2))
            if breakdown:
                count = int(m.group(1)) if m.group(1) else sum(breakdown.values())
                breakdown["total"] = count
                metrics["steps"] = _merge_metrics(metrics["steps"], breakdown)
                metrics["raw_summary"].append(clean)
            continue

        m = _CUCUMBER_TIME_RE.search(clean)
        if m and re.match(r"^\d+m", clean):
            dur, exec_dur = m.group(1), m.group(2)
            if metrics["duration"] is None:
                metrics["duration"] = dur
                metrics["executing_steps_duration"] = exec_dur
            else:
                metrics["duration"] += f" + {dur}"
                if exec_dur:
                    metrics["executing_steps_duration"] = (
                        (metrics["executing_steps_duration"] or "") + f" + {exec_dur}"
                    )
            metrics["raw_summary"].append(clean)

    return metrics


def cucumber_metrics_passed(cucumber_metrics: dict) -> bool:
    """Return True when parsed Cucumber metrics explicitly describe a green run."""
    if not isinstance(cucumber_metrics, dict):
        return False

    scenarios = cucumber_metrics.get("scenarios") or {}
    steps = cucumber_metrics.get("steps") or {}
    if not scenarios and not steps:
        return False

    for bucket in (scenarios, steps):
        for status in _CUCUMBER_BLOCKING_STATUSES:
            if int(bucket.get(status, 0) or 0) > 0:
                return False

    sc_total = int(scenarios.get("total", 0) or 0)
    sc_passed = int(scenarios.get("passed", 0) or 0)
    if sc_total > 0:
        return sc_passed > 0

    st_total = int(steps.get("total", 0) or 0)
    st_passed = int(steps.get("passed", 0) or 0)
    return st_total > 0 and st_passed == st_total


_CONTAINER_EXIT_NONZERO_RE = re.compile(
    r"exited with code [1-9]\d*", re.IGNORECASE
)


def tests_passed(docker_result: dict) -> bool:
    """
    Determina se a execução Docker foi bem-sucedida.

    Ordem de verificação (da mais específica para a mais genérica):
    1. Timeout/erro interno do runner → falhou
    2. Cucumber reportou falha/undefined → falhou
    3. Cucumber reportou passagem → passou
    4. returncode != 0 sem summary verde → falhou
    5. Container auxiliar saiu com código não-zero sem summary verde → falhou
    6. Nenhum summary Cucumber + fail markers presentes → falhou
    7. Sem nenhum indicador → passou (raro, mas possível em dry-run)
    """
    if docker_result["returncode"] in (-1, -2):
        return False

    full_log  = docker_result["full_log"]
    lower_log = full_log.lower()
    metrics = parse_cucumber_output(full_log)

    # Verifica resultados Cucumber explícitos
    if _CUCUMBER_FAILED_RE.search(full_log):
        return False
    if _CUCUMBER_UNDEFINED_RE.search(full_log):
        return False
    if cucumber_metrics_passed(metrics):
        return True
    if _CUCUMBER_PASSED_RE.search(full_log):
        return True

    if docker_result["returncode"] != 0:
        return False

    # Detecta saída não-zero de qualquer container ("exited with code 1", "code 2", etc.).
    # Fica depois do resumo Cucumber verde porque serviços auxiliares podem ser
    # encerrados pelo compose após o container de testes concluir com sucesso.
    if _CONTAINER_EXIT_NONZERO_RE.search(full_log):
        return False

    # Nenhum summary Cucumber — verifica fail markers (runtime errors, crashes etc.)
    if any(m in lower_log for m in _FAIL_MARKERS):
        return False

    # Sem nenhum indicador → conservador: só considera sucesso se não há output de erro
    return True

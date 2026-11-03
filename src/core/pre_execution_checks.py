"""Inferência e execução de checks locais leves antes do Docker."""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from src.core.audit_logger import AuditLogger
from src.core.policy_engine import PolicyAction, PolicyEngine
from src.utils.cucumber_parser import strip_ansi

_POLICY_ENGINE = PolicyEngine()
_AUDIT_LOGGER = AuditLogger()


@dataclass(frozen=True)
class PreExecutionCheck:
    """Check local inferido a partir do projeto."""

    stage: str
    command: str
    origin: str
    timeout_seconds: int = 20


@dataclass(frozen=True)
class PreExecutionCheckResult:
    """Resultado estruturado da execução de um check local."""

    stage: str
    status: str  # passed | failed | skipped
    command: Optional[str]
    origin: Optional[str]
    summary: str
    output: str = ""
    returncode: Optional[int] = None
    elapsed_ms: int = 0
    reason: Optional[str] = None

    def to_stage_dict(self) -> dict:
        passed = self.status in {"passed", "skipped"}
        blocking = self.status == "failed"
        return {
            "name": self.stage,
            "passed": passed,
            "blocking": blocking,
            "status": self.status,
            "errors": 0 if self.status != "failed" else 1,
            "warnings": 0 if self.status != "skipped" else 1,
            "summary": self.summary,
            "command": self.command,
            "origin": self.origin,
            "returncode": self.returncode,
            "elapsed_ms": self.elapsed_ms,
            "reason": self.reason,
        }


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _find_feature_file(snapshot_path: Path, scenario_name: str) -> Optional[Path]:
    if not scenario_name:
        return None
    for feature_file in snapshot_path.rglob("*.feature"):
        if "node_modules" in feature_file.parts:
            continue
        try:
            content = feature_file.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if scenario_name.lower() in content.lower():
            return feature_file
    return None


def _target_relative(snapshot_path: Path, target_file: Optional[str]) -> Optional[str]:
    if not target_file:
        return None
    try:
        return str(Path(target_file).resolve().relative_to(snapshot_path.resolve()))
    except Exception:
        try:
            return str(Path(target_file))
        except Exception:
            return None


def _append_target_if_supported(command: str, target_relative: Optional[str]) -> str:
    if not target_relative:
        return command

    lowered = command.lower()
    if any(marker in lowered for marker in ("eslint", "biome", "prettier", "rubocop", "ruff", "flake8")):
        if target_relative not in command:
            return f"{command} {shlex.quote(target_relative)}"
    return command


def _rewrite_with_local_wrapper(command: str, snapshot_path: Path) -> str:
    """Prefere wrappers/binstubs locais quando o comando usa entrypoints genéricos."""
    try:
        parts = shlex.split(command)
    except Exception:
        return command

    if not parts:
        return command

    executable = parts[0]
    local_entrypoints = {
        "eslint": snapshot_path / "node_modules" / ".bin" / "eslint",
        "biome": snapshot_path / "node_modules" / ".bin" / "biome",
        "prettier": snapshot_path / "node_modules" / ".bin" / "prettier",
        "tsc": snapshot_path / "node_modules" / ".bin" / "tsc",
        "vitest": snapshot_path / "node_modules" / ".bin" / "vitest",
        "jest": snapshot_path / "node_modules" / ".bin" / "jest",
        "rubocop": snapshot_path / "bin" / "rubocop",
        "rspec": snapshot_path / "bin" / "rspec",
        "cucumber": snapshot_path / "bin" / "cucumber",
        "mvn": snapshot_path / "mvnw",
        "gradle": snapshot_path / "gradlew",
    }

    candidate = local_entrypoints.get(executable)
    if candidate and candidate.exists():
        if executable == "mvn":
            parts[0] = "./mvnw"
        elif executable == "gradle":
            parts[0] = "./gradlew"
        else:
            parts[0] = str(candidate.relative_to(snapshot_path))
        return " ".join(shlex.quote(part) for part in parts)

    return command


def _infer_node_checks(
    snapshot_path: Path,
    target_relative: Optional[str],
    scenario_name: Optional[str],
) -> Dict[str, PreExecutionCheck]:
    package_json = snapshot_path / "package.json"
    if not package_json.exists():
        return {}

    data = _read_json(package_json)
    scripts = data.get("scripts") or {}
    checks: Dict[str, PreExecutionCheck] = {}

    preferred_scripts = {
        "lint": ["lint:steps", "lint:cucumber", "lint"],
    }

    for stage, names in preferred_scripts.items():
        for name in names:
            script = scripts.get(name)
            if not script:
                continue
            command = script.strip()
            if stage == "lint":
                command = _append_target_if_supported(command, target_relative)
            command = _rewrite_with_local_wrapper(command, snapshot_path)
            checks[stage] = PreExecutionCheck(
                stage=stage,
                command=command,
                origin=f"package.json:scripts.{name}",
                timeout_seconds=20,
            )
            break

    return checks


def _infer_ruby_checks(
    snapshot_path: Path,
    target_relative: Optional[str],
    scenario_name: Optional[str],
) -> Dict[str, PreExecutionCheck]:
    gemfile = snapshot_path / "Gemfile"
    if not gemfile.exists():
        return {}

    content = gemfile.read_text(encoding="utf-8", errors="replace").lower()
    checks: Dict[str, PreExecutionCheck] = {}

    if "rubocop" in content:
        rubocop_binstub = snapshot_path / "bin" / "rubocop"
        if rubocop_binstub.exists():
            command = "bin/rubocop"
            if target_relative:
                command += f" {shlex.quote(target_relative)}"
            checks["lint"] = PreExecutionCheck(
                stage="lint",
                command=command,
                origin="bin/rubocop",
                timeout_seconds=20,
            )

    return checks


def _infer_java_checks(snapshot_path: Path) -> Dict[str, PreExecutionCheck]:
    pom_xml = snapshot_path / "pom.xml"
    gradle_files = [snapshot_path / "build.gradle", snapshot_path / "build.gradle.kts"]
    checks: Dict[str, PreExecutionCheck] = {}

    mvnw = snapshot_path / "mvnw"
    if pom_xml.exists() and mvnw.exists():
        content = pom_xml.read_text(encoding="utf-8", errors="replace").lower()
        if "spotless" in content:
            checks["lint"] = PreExecutionCheck(
                stage="lint",
                command="./mvnw -q -DskipTests spotless:check",
                origin="pom.xml:spotless",
                timeout_seconds=30,
            )
        elif "checkstyle" in content:
            checks["lint"] = PreExecutionCheck(
                stage="lint",
                command="./mvnw -q -DskipTests checkstyle:check",
                origin="pom.xml:checkstyle",
                timeout_seconds=30,
            )
        return checks

    gradlew = snapshot_path / "gradlew"
    if gradlew.exists():
        for gradle_file in gradle_files:
            if not gradle_file.exists():
                continue
            content = gradle_file.read_text(encoding="utf-8", errors="replace").lower()
            if "spotless" in content:
                checks["lint"] = PreExecutionCheck(
                    stage="lint",
                    command="./gradlew spotlessCheck",
                    origin=f"{gradle_file.name}:spotless",
                    timeout_seconds=30,
                )
                break
            if "checkstyle" in content:
                checks["lint"] = PreExecutionCheck(
                    stage="lint",
                    command="./gradlew checkstyleMain",
                    origin=f"{gradle_file.name}:checkstyle",
                    timeout_seconds=30,
                )
                break

    return checks


def infer_pre_execution_checks(
    snapshot_path: Optional[str],
    language: str,
    *,
    target_file: Optional[str] = None,
    scenario_name: Optional[str] = None,
) -> Dict[str, PreExecutionCheck]:
    """Infere checks locais seguros a partir dos arquivos do projeto."""

    if not snapshot_path:
        return {}

    repo_path = Path(snapshot_path)
    if not repo_path.exists():
        return {}

    normalized_language = (language or "").lower()
    target_relative = _target_relative(repo_path, target_file)

    if normalized_language in {"nodejs", "javascript", "typescript"}:
        return _infer_node_checks(repo_path, target_relative, scenario_name)
    if normalized_language == "ruby":
        return _infer_ruby_checks(repo_path, target_relative, scenario_name)
    if normalized_language == "java":
        return _infer_java_checks(repo_path)
    return {}


def _is_local_runtime_unavailable(check: PreExecutionCheck, output: str) -> bool:
    """Detecta quando o comando falhou por ausência do runtime local, não pelo código."""
    command = (check.command or "").lower()

    lowered = (output or "").lower()
    ruby_markers = (
        "bundler::gemnotfound",
        "bundler: failed to load command",
        "could not find gem",
        "in any of the sources",
        "could not locate gemfile",
        "your ruby version is",
        "loaderror: cannot load such file",
    )
    node_markers = (
        "cannot find module 'eslint'",
        "cannot find module \"eslint\"",
        "cannot find module '@typescript-eslint",
        "cannot find module \"@typescript-eslint",
        "cannot find package",
        "failed to load plugin",
        "failed to load parser",
        "local package.json exists, but node_modules missing",
        "error [err_module_not_found]",
    )
    java_markers = (
        "java_home is not set",
        "unable to locate a java runtime",
        "no java runtime present",
        "could not find or load main class org.gradle.wrapper.gradlewrappermain",
        "classnotfoundexception: org.gradle.wrapper.gradlewrappermain",
    )

    if any(marker in command for marker in ("bundle exec", "rubocop", "rspec", "cucumber", "ruby ", "bin/rubocop", "bin/rspec", "bin/cucumber")):
        return any(marker in lowered for marker in ruby_markers)

    if any(
        marker in command
        for marker in (
            "node_modules/.bin/",
            "eslint",
            "biome",
            "prettier",
            "tsc",
            "vitest",
            "jest",
            "npm ",
            "yarn ",
            "pnpm ",
            "bun ",
            "node ",
        )
    ):
        return any(marker in lowered for marker in node_markers)

    if any(marker in command for marker in ("./mvnw", "mvn ", "./gradlew", "gradle ", "spotless", "checkstyle")):
        return any(marker in lowered for marker in java_markers)

    return False


def run_pre_execution_checks(
    checks: Dict[str, PreExecutionCheck],
    *,
    snapshot_path: Optional[str],
    audit_context: Optional[dict] = None,
) -> Dict[str, PreExecutionCheckResult]:
    """Executa checks inferidos de forma segura e observável."""

    results: Dict[str, PreExecutionCheckResult] = {}
    if not snapshot_path:
        return results

    cwd = Path(snapshot_path)
    if not cwd.exists():
        return results

    for stage, check in checks.items():
        action = PolicyAction(
            action_type="execute_command",
            command=check.command,
            metadata={"stage": stage, "origin": check.origin},
        )
        decision = _POLICY_ENGINE.evaluate(action)

        if decision.decision != "allow":
            reason = "policy_deny" if decision.decision == "deny" else "policy_requires_confirmation"
            results[stage] = PreExecutionCheckResult(
                stage=stage,
                status="skipped",
                command=check.command,
                origin=check.origin,
                summary=f"check local não executado por política ({decision.reason})",
                reason=reason,
            )
            _AUDIT_LOGGER.log_action(
                action=action,
                decision=decision,
                outcome="not_executed",
                context=audit_context,
                details={"stage": stage, "origin": check.origin, "reason": reason},
            )
            continue

        started_at = time.perf_counter()
        try:
            proc = subprocess.run(
                check.command,
                shell=True,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=check.timeout_seconds,
            )
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            output = strip_ansi(((proc.stdout or "") + "\n" + (proc.stderr or "")).strip())
            lowered_output = output.lower()

            if proc.returncode == 0:
                results[stage] = PreExecutionCheckResult(
                    stage=stage,
                    status="passed",
                    command=check.command,
                    origin=check.origin,
                    summary=f"check local ok ({check.origin})",
                    output=output[-4000:],
                    returncode=proc.returncode,
                    elapsed_ms=elapsed_ms,
                )
                _AUDIT_LOGGER.log_action(
                    action=action,
                    decision=decision,
                    outcome="passed",
                    context=audit_context,
                    details={
                        "stage": stage,
                        "origin": check.origin,
                        "elapsed_ms": elapsed_ms,
                        "returncode": proc.returncode,
                    },
                )
            elif proc.returncode == 127 or "not found" in lowered_output:
                results[stage] = PreExecutionCheckResult(
                    stage=stage,
                    status="skipped",
                    command=check.command,
                    origin=check.origin,
                    summary="check local indisponível no host atual",
                    output=output[-2000:],
                    returncode=proc.returncode,
                    elapsed_ms=elapsed_ms,
                    reason="command_unavailable",
                )
                _AUDIT_LOGGER.log_action(
                    action=action,
                    decision=decision,
                    outcome="skipped",
                    context=audit_context,
                    details={
                        "stage": stage,
                        "origin": check.origin,
                        "elapsed_ms": elapsed_ms,
                        "returncode": proc.returncode,
                        "reason": "command_unavailable",
                    },
                )
            elif _is_local_runtime_unavailable(check, output):
                results[stage] = PreExecutionCheckResult(
                    stage=stage,
                    status="skipped",
                    command=check.command,
                    origin=check.origin,
                    summary="check local depende de runtime indisponível no host; usar Docker como fonte de verdade",
                    output=output[-3000:],
                    returncode=proc.returncode,
                    elapsed_ms=elapsed_ms,
                    reason="local_runtime_unavailable",
                )
                _AUDIT_LOGGER.log_action(
                    action=action,
                    decision=decision,
                    outcome="skipped",
                    context=audit_context,
                    details={
                        "stage": stage,
                        "origin": check.origin,
                        "elapsed_ms": elapsed_ms,
                        "returncode": proc.returncode,
                        "reason": "local_runtime_unavailable",
                    },
                )
            else:
                results[stage] = PreExecutionCheckResult(
                    stage=stage,
                    status="failed",
                    command=check.command,
                    origin=check.origin,
                    summary=f"check local falhou ({check.origin})",
                    output=output[-4000:],
                    returncode=proc.returncode,
                    elapsed_ms=elapsed_ms,
                    reason="non_zero_exit",
                )
                _AUDIT_LOGGER.log_action(
                    action=action,
                    decision=decision,
                    outcome="failed",
                    context=audit_context,
                    details={
                        "stage": stage,
                        "origin": check.origin,
                        "elapsed_ms": elapsed_ms,
                        "returncode": proc.returncode,
                        "reason": "non_zero_exit",
                    },
                )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            output = strip_ansi((((exc.stdout or "") if isinstance(exc.stdout, str) else "") + "\n" + ((exc.stderr or "") if isinstance(exc.stderr, str) else "")).strip())
            results[stage] = PreExecutionCheckResult(
                stage=stage,
                status="skipped",
                command=check.command,
                origin=check.origin,
                summary="check local excedeu timeout e foi ignorado",
                output=output[-2000:],
                elapsed_ms=elapsed_ms,
                reason="timeout",
            )
            _AUDIT_LOGGER.log_action(
                action=action,
                decision=decision,
                outcome="skipped",
                context=audit_context,
                details={
                    "stage": stage,
                    "origin": check.origin,
                    "elapsed_ms": elapsed_ms,
                    "reason": "timeout",
                },
            )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            results[stage] = PreExecutionCheckResult(
                stage=stage,
                status="skipped",
                command=check.command,
                origin=check.origin,
                summary="check local não pôde ser executado no host atual",
                output=str(exc),
                elapsed_ms=elapsed_ms,
                reason="execution_error",
            )
            _AUDIT_LOGGER.log_action(
                action=action,
                decision=decision,
                outcome="skipped",
                context=audit_context,
                details={
                    "stage": stage,
                    "origin": check.origin,
                    "elapsed_ms": elapsed_ms,
                    "reason": "execution_error",
                    "error": str(exc),
                },
            )

    return results

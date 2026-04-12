"""Inferência e execução de checks locais antes do Docker."""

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
        passed = self.status == "passed"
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
        "typecheck": ["typecheck", "check-types", "tsc"],
        "focused_tests": ["test:steps", "test:bdd", "test:cucumber", "cucumber", "test"],
    }

    for stage, names in preferred_scripts.items():
        for name in names:
            script = scripts.get(name)
            if not script:
                continue
            command = script.strip()
            if stage == "lint":
                command = _append_target_if_supported(command, target_relative)
            checks[stage] = PreExecutionCheck(
                stage=stage,
                command=command,
                origin=f"package.json:scripts.{name}",
                timeout_seconds=20 if stage != "focused_tests" else 30,
            )
            break

    tsc_bin = snapshot_path / "node_modules" / ".bin" / "tsc"
    if "typecheck" not in checks and (snapshot_path / "tsconfig.json").exists() and tsc_bin.exists():
        checks["typecheck"] = PreExecutionCheck(
            stage="typecheck",
            command=f"{shlex.quote(str(tsc_bin))} --noEmit --pretty false",
            origin="node_modules/.bin/tsc",
            timeout_seconds=20,
        )

    cucumber_bin = snapshot_path / "node_modules" / ".bin" / "cucumber-js"
    feature_file = _find_feature_file(snapshot_path, scenario_name or "")
    if "focused_tests" not in checks and cucumber_bin.exists() and feature_file and scenario_name:
        relative_feature = feature_file.resolve().relative_to(snapshot_path.resolve())
        checks["focused_tests"] = PreExecutionCheck(
            stage="focused_tests",
            command=(
                f"{shlex.quote(str(cucumber_bin))} --dry-run "
                f"--name {shlex.quote(scenario_name)} {shlex.quote(str(relative_feature))}"
            ),
            origin="node_modules/.bin/cucumber-js",
            timeout_seconds=30,
        )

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
        command = "bundle exec rubocop"
        if target_relative:
            command += f" {shlex.quote(target_relative)}"
        checks["lint"] = PreExecutionCheck(
            stage="lint",
            command=command,
            origin="Gemfile:rubocop",
            timeout_seconds=20,
        )

    feature_file = _find_feature_file(snapshot_path, scenario_name or "")
    if ("cucumber" in content or feature_file) and feature_file and scenario_name:
        relative_feature = feature_file.resolve().relative_to(snapshot_path.resolve())
        checks["focused_tests"] = PreExecutionCheck(
            stage="focused_tests",
            command=(
                f"bundle exec cucumber --dry-run --name "
                f"{shlex.quote(scenario_name)} {shlex.quote(str(relative_feature))}"
            ),
            origin="Gemfile:cucumber",
            timeout_seconds=30,
        )

    return checks


def _infer_java_checks(snapshot_path: Path) -> Dict[str, PreExecutionCheck]:
    checks: Dict[str, PreExecutionCheck] = {}

    if (snapshot_path / "pom.xml").exists():
        mvn_command = "./mvnw -q -DskipTests test-compile" if (snapshot_path / "mvnw").exists() else "mvn -q -DskipTests test-compile"
        checks["typecheck"] = PreExecutionCheck(
            stage="typecheck",
            command=mvn_command,
            origin="pom.xml",
            timeout_seconds=40,
        )
        return checks

    gradle_file = snapshot_path / "build.gradle"
    gradle_kts = snapshot_path / "build.gradle.kts"
    if gradle_file.exists() or gradle_kts.exists():
        gradle_command = "./gradlew -q testClasses" if (snapshot_path / "gradlew").exists() else "gradle -q testClasses"
        checks["typecheck"] = PreExecutionCheck(
            stage="typecheck",
            command=gradle_command,
            origin="build.gradle",
            timeout_seconds=40,
        )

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

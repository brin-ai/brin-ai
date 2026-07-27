"""Helpers for selecting the best observable attempt in a trajectory."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional


def cucumber_metrics_from_attempt(attempt: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return Cucumber metrics stored directly or inside trajectory metadata."""
    if not isinstance(attempt, Mapping):
        return {}

    metrics = attempt.get("cucumber_metrics")
    if isinstance(metrics, Mapping):
        return dict(metrics)

    outcome = attempt.get("execution_outcome")
    if not isinstance(outcome, Mapping):
        control = attempt.get("trajectory_control")
        if isinstance(control, Mapping):
            outcome = control.get("execution_outcome")

    if isinstance(outcome, Mapping):
        scenarios = outcome.get("scenarios")
        steps = outcome.get("steps")
        if isinstance(scenarios, Mapping) or isinstance(steps, Mapping):
            return {
                "scenarios": dict(scenarios or {}),
                "steps": dict(steps or {}),
            }

    return {}


def has_cucumber_metrics(metrics: Mapping[str, Any] | None) -> bool:
    if not isinstance(metrics, Mapping):
        return False
    scenarios = metrics.get("scenarios") or {}
    steps = metrics.get("steps") or {}
    return bool(scenarios or steps)


def cucumber_metric_counts(metrics: Mapping[str, Any] | None) -> dict[str, int]:
    metrics = metrics or {}
    scenarios = metrics.get("scenarios") or {}
    steps = metrics.get("steps") or {}
    return {
        "scenarios_passed": int(scenarios.get("passed", 0) or 0),
        "scenarios_failed": int(scenarios.get("failed", 0) or 0),
        "scenarios_total": int(scenarios.get("total", 0) or 0),
        "steps_passed": int(steps.get("passed", 0) or 0),
        "steps_failed": int(steps.get("failed", 0) or 0),
        "steps_total": int(steps.get("total", 0) or 0),
    }


def attempt_has_observable_execution(attempt: Mapping[str, Any] | None) -> bool:
    if not isinstance(attempt, Mapping):
        return False
    return attempt.get("passed") is True or has_cucumber_metrics(
        cucumber_metrics_from_attempt(attempt)
    )


def attempt_quality_key(attempt: Mapping[str, Any] | None) -> tuple[int, ...]:
    """Comparable key where larger means better observable execution quality.

    The key intentionally rewards observable Cucumber output even when nothing
    fully passed. A real 0/3 execution is more informative than a later parser,
    lint, or agent failure with no metrics.

    Attempt order is not part of this quality score. Use
    ``attempt_selection_key`` when choosing one attempt to report.
    """
    if not isinstance(attempt, Mapping):
        return (-1,)

    metrics = cucumber_metrics_from_attempt(attempt)
    counts = cucumber_metric_counts(metrics)
    return (
        1 if attempt.get("passed") is True else 0,
        1 if has_cucumber_metrics(metrics) else 0,
        counts["scenarios_passed"],
        counts["steps_passed"],
        counts["scenarios_total"],
        counts["steps_total"],
        1 if attempt.get("returncode") == 0 else 0,
        1
        if attempt.get("returncode") is not None and not attempt.get("skipped_docker")
        else 0,
    )


def _attempt_number(attempt: Mapping[str, Any] | None) -> int:
    if not isinstance(attempt, Mapping):
        return 0
    try:
        return int(attempt.get("attempt", 0) or 0)
    except (TypeError, ValueError):
        return 0


def attempt_selection_key(attempt: Mapping[str, Any] | None) -> tuple[int, ...]:
    """Comparable key for selecting the reportable best attempt.

    Ties on observed quality go to the earliest real attempt, so if attempts 2
    and 3 both pass 8/9 steps, attempt 2 remains the best attempt.
    """
    attempt_number = _attempt_number(attempt)
    # Missing/invalid attempt numbers should not beat a real numbered attempt.
    tie_break = -attempt_number if attempt_number > 0 else -1_000_000_000
    return (*attempt_quality_key(attempt), tie_break)


def select_best_attempt(
    attempts: list[Any] | tuple[Any, ...] | None,
) -> Optional[dict[str, Any]]:
    """Select the best attempt across the whole trajectory."""
    best: Optional[dict[str, Any]] = None
    best_key: tuple[int, ...] | None = None
    for attempt in attempts or []:
        if not isinstance(attempt, dict) or not attempt_has_observable_execution(attempt):
            continue
        key = attempt_selection_key(attempt)
        if best_key is None or key > best_key:
            best = attempt
            best_key = key
    return best


def read_attempt_code(attempt: Mapping[str, Any] | None) -> str:
    """Load the code snapshot saved for an attempt, when a replay path exists."""
    if not isinstance(attempt, Mapping):
        return ""

    replay = attempt.get("replay")
    code_path = None
    if isinstance(replay, Mapping):
        code_path = replay.get("code_path")
    code_path = code_path or attempt.get("code_path")
    if not code_path:
        return ""

    try:
        path = Path(str(code_path))
        if path.is_file():
            return path.read_text(encoding="utf-8")
    except OSError:
        return ""
    return ""

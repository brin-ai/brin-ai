"""Helpers for reporting ordered tool usage across a pipeline trajectory."""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Optional

from src.core.best_attempt import select_best_attempt


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value if value is not None else default)
    except (TypeError, ValueError):
        return default


def _as_bool_or_none(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    return None


def _ordered_unique(values: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        unique.append(text)
    return unique


def _compact_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return "[]"


def _event_optional_fields(event: Mapping[str, Any]) -> dict[str, Any]:
    optional: dict[str, Any] = {}
    for key in ("error_type", "error_message", "arguments", "output_preview"):
        value = event.get(key)
        if value not in (None, "", {}, []):
            optional[key] = value
    return optional


def _agent_tool_items(agent_tools: Iterable[Any] | Mapping[str, Any] | None) -> list[Any]:
    if agent_tools is None:
        return []
    if isinstance(agent_tools, Mapping):
        return [agent_tools]
    return list(agent_tools)


def build_stage_tool_trace(
    agent_tools: Iterable[Any] | Mapping[str, Any] | None,
    *,
    stage: str,
    attempt: Optional[int] = None,
    phase: Optional[str] = None,
    correction_strategy: Optional[str] = None,
    passed: Optional[bool] = None,
    failure_reason: Optional[str] = None,
) -> dict[str, Any]:
    """Build an ordered tool trace for one stage or attempt."""
    events: list[dict[str, Any]] = []
    agents: list[dict[str, Any]] = []
    fallback_total_calls = 0
    fallback_successful_calls = 0
    fallback_failed_calls = 0

    for agent_index, item in enumerate(_agent_tool_items(agent_tools), start=1):
        if not isinstance(item, Mapping):
            continue

        role = str(item.get("role") or "")
        agent_name = str(item.get("agent_name") or "")
        runtime = item.get("tool_runtime") or {}
        if not isinstance(runtime, Mapping):
            runtime = {}

        raw_events = runtime.get("events") or []
        agent_events: list[dict[str, Any]] = []
        agent_event_order = 0
        runtime_unique = runtime.get("unique_tools") or []

        for raw_event in raw_events:
            if not isinstance(raw_event, Mapping):
                continue
            tool_name = str(raw_event.get("tool_name") or raw_event.get("name") or "unknown")
            agent_event_order += 1
            normalized = {
                "order": len(events) + 1,
                "agent_order": agent_event_order,
                "agent_index": agent_index,
                "role": role,
                "agent_name": agent_name,
                "tool_name": tool_name,
                "status": str(raw_event.get("status") or "unknown"),
                "latency_ms": _as_int(raw_event.get("latency_ms")),
                "payload_bytes": _as_int(raw_event.get("payload_bytes")),
                "response_bytes": _as_int(raw_event.get("response_bytes")),
                "execution_mode": str(raw_event.get("execution_mode") or ""),
                **_event_optional_fields(raw_event),
            }
            agent_events.append(normalized)
            events.append(normalized)

        runtime_total_calls = _as_int(runtime.get("total_calls"), len(agent_events))
        runtime_successful_calls = _as_int(
            runtime.get("successful_calls"),
            sum(1 for event in agent_events if event.get("status") == "success"),
        )
        runtime_failed_calls = _as_int(
            runtime.get("failed_calls"),
            sum(1 for event in agent_events if event.get("status") == "failed"),
        )
        fallback_total_calls += runtime_total_calls
        fallback_successful_calls += runtime_successful_calls
        fallback_failed_calls += runtime_failed_calls

        agent_sequence = [event["tool_name"] for event in agent_events]
        fallback_sequence = _ordered_unique(runtime_unique)
        if not agent_sequence and runtime_total_calls <= 0 and not fallback_sequence:
            continue
        agents.append(
            {
                "role": role,
                "agent_name": agent_name,
                "total_calls": runtime_total_calls,
                "successful_calls": runtime_successful_calls,
                "failed_calls": runtime_failed_calls,
                "unique_tools": _ordered_unique(agent_sequence or fallback_sequence),
                "tool_sequence": agent_sequence or fallback_sequence,
                "events": agent_events,
            }
        )

    event_sequence = [event["tool_name"] for event in events]
    tool_sequence = event_sequence or [
        tool for agent in agents for tool in (agent.get("tool_sequence") or [])
    ]
    successful_calls = sum(1 for event in events if event.get("status") == "success")
    failed_calls = sum(1 for event in events if event.get("status") == "failed")
    total_calls = len(events) if events else fallback_total_calls

    trace: dict[str, Any] = {
        "stage": stage,
        "total_calls": total_calls,
        "successful_calls": successful_calls if events else fallback_successful_calls,
        "failed_calls": failed_calls if events else fallback_failed_calls,
        "unique_tools": _ordered_unique(tool_sequence),
        "tool_sequence": tool_sequence,
        "agents": agents,
        "events": events,
    }
    if attempt is not None:
        trace["attempt"] = attempt
    if phase is not None:
        trace["phase"] = phase
    if correction_strategy is not None:
        trace["correction_strategy"] = correction_strategy
    if passed is not None:
        trace["passed"] = passed
    if failure_reason is not None:
        trace["failure_reason"] = failure_reason
    return trace


def _best_attempt_number(result: Mapping[str, Any]) -> int:
    raw_best = result.get("best_attempt")
    best = _as_int(raw_best)
    if best > 0:
        return best

    reported = result.get("reported_attempt")
    if isinstance(reported, Mapping):
        best = _as_int(reported.get("attempt"))
        if best > 0:
            return best

    for attempt in result.get("attempts_log") or []:
        if isinstance(attempt, Mapping) and attempt.get("passed") is True:
            best = _as_int(attempt.get("attempt"))
            if best > 0:
                return best

    selected = select_best_attempt(result.get("attempts_log"))
    if selected:
        return _as_int(selected.get("attempt"))
    return 0


def _summarize_by_agent(stage_traces: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], dict[str, Any]] = {}
    for stage_trace in stage_traces:
        for event in stage_trace.get("events") or []:
            if not isinstance(event, Mapping):
                continue
            key = (str(event.get("role") or ""), str(event.get("agent_name") or ""))
            bucket = buckets.setdefault(
                key,
                {
                    "role": key[0],
                    "agent_name": key[1],
                    "total_calls": 0,
                    "successful_calls": 0,
                    "failed_calls": 0,
                    "unique_tools": [],
                    "tool_sequence": [],
                },
            )
            tool_name = str(event.get("tool_name") or "unknown")
            bucket["total_calls"] += 1
            if event.get("status") == "success":
                bucket["successful_calls"] += 1
            elif event.get("status") == "failed":
                bucket["failed_calls"] += 1
            bucket["tool_sequence"].append(tool_name)
            bucket["unique_tools"] = _ordered_unique(bucket["unique_tools"] + [tool_name])
    return list(buckets.values())


def build_tool_trace(result: Mapping[str, Any] | None) -> dict[str, Any]:
    """Build a trajectory-level ordered tool trace from a pipeline result."""
    if not isinstance(result, Mapping):
        result = {}

    planning_tools = result.get("planning_agent_tools")
    if planning_tools is None and isinstance(result.get("planning_stage"), Mapping):
        planning_tools = (result.get("planning_stage") or {}).get("agent_tools")

    planning = build_stage_tool_trace(planning_tools or [], stage="planning")
    attempts: list[dict[str, Any]] = []
    for attempt in result.get("attempts_log") or []:
        if not isinstance(attempt, Mapping):
            continue
        attempts.append(
            build_stage_tool_trace(
                attempt.get("agent_tools") or [],
                stage="attempt",
                attempt=_as_int(attempt.get("attempt")),
                phase=str(attempt.get("phase") or ""),
                correction_strategy=str(attempt.get("correction_strategy") or ""),
                passed=_as_bool_or_none(attempt.get("passed")),
                failure_reason=str(attempt.get("failure_reason") or ""),
            )
        )

    best_attempt_number = _best_attempt_number(result)
    best_attempt_trace = next(
        (
            attempt_trace
            for attempt_trace in attempts
            if _as_int(attempt_trace.get("attempt")) == best_attempt_number
        ),
        None,
    )

    all_stage_traces = [planning, *attempts]
    tool_sequence = [
        event["tool_name"]
        for stage_trace in all_stage_traces
        for event in stage_trace.get("events", [])
    ]
    total_calls = sum(_as_int(stage_trace.get("total_calls")) for stage_trace in all_stage_traces)
    successful_calls = sum(
        _as_int(stage_trace.get("successful_calls")) for stage_trace in all_stage_traces
    )
    failed_calls = sum(_as_int(stage_trace.get("failed_calls")) for stage_trace in all_stage_traces)

    return {
        "schema_version": 1,
        "planning": planning,
        "attempts": attempts,
        "best_attempt": best_attempt_trace,
        "totals": {
            "total_calls": total_calls,
            "successful_calls": successful_calls,
            "failed_calls": failed_calls,
            "unique_tools": _ordered_unique(tool_sequence),
        },
        "tool_sequence": tool_sequence,
        "by_agent": _summarize_by_agent(all_stage_traces),
    }


def attach_tool_trace(result: dict[str, Any]) -> dict[str, Any]:
    """Attach normalized tool traces to the result and nested attempts."""
    trace = build_tool_trace(result)
    result["tool_trace"] = trace

    planning_stage = result.get("planning_stage")
    if isinstance(planning_stage, dict):
        planning_stage["tool_trace"] = trace["planning"]

    attempt_logs = [
        attempt for attempt in (result.get("attempts_log") or []) if isinstance(attempt, dict)
    ]
    for attempt, attempt_trace in zip(attempt_logs, trace["attempts"]):
        attempt["tool_trace"] = attempt_trace

    best_attempt_trace = trace.get("best_attempt")
    if isinstance(best_attempt_trace, dict):
        result["best_attempt_tool_trace"] = best_attempt_trace
        result["best_attempt_tool_calls"] = best_attempt_trace.get("total_calls", 0)
        result["best_attempt_tool_sequence"] = best_attempt_trace.get("tool_sequence", [])
    else:
        result["best_attempt_tool_trace"] = None
        result["best_attempt_tool_calls"] = 0
        result["best_attempt_tool_sequence"] = []

    return trace


def csv_tool_trace_fields(result: Mapping[str, Any]) -> dict[str, Any]:
    """Compact CSV-friendly representation of the ordered tool trace."""
    trace = build_tool_trace(result)
    if trace.get("totals", {}).get("total_calls", 0) == 0 and isinstance(
        result.get("tool_trace"), Mapping
    ):
        trace = dict(result.get("tool_trace") or {})

    planning = trace.get("planning") or {}
    best = trace.get("best_attempt") or {}
    planning_by_agent = [
        {
            "role": agent.get("role"),
            "agent_name": agent.get("agent_name"),
            "tools": agent.get("tool_sequence") or [],
        }
        for agent in planning.get("agents", [])
    ]
    stage_payload = []
    if planning.get("total_calls") or planning.get("agents") or planning.get("tool_sequence"):
        stage_payload.append(
            {
                "stage": "planning",
                "attempt": None,
                "phase": "planning",
                "strategy": "planning",
                "tools": planning.get("tool_sequence") or [],
                "by_agent": planning_by_agent,
            }
        )
    stage_payload.extend(
        {
            "stage": "attempt",
            "attempt": attempt.get("attempt"),
            "phase": attempt.get("phase"),
            "strategy": attempt.get("correction_strategy"),
            "tools": attempt.get("tool_sequence") or [],
            "by_agent": [
                {
                    "role": agent.get("role"),
                    "agent_name": agent.get("agent_name"),
                    "tools": agent.get("tool_sequence") or [],
                }
                for agent in attempt.get("agents", [])
            ],
        }
        for attempt in trace.get("attempts", [])
    )
    best_by_agent = [
        {
            "role": agent.get("role"),
            "agent_name": agent.get("agent_name"),
            "tools": agent.get("tool_sequence") or [],
        }
        for agent in best.get("agents", [])
    ]

    return {
        "tool_calls_total": _as_int((trace.get("totals") or {}).get("total_calls")),
        "tool_sequence_full": "|".join(trace.get("tool_sequence") or []),
        "tool_sequence_by_stage": _compact_json(stage_payload),
        # Keep the old column name, but include planning too so a single CSV
        # cell shows the complete snapshot trajectory in call order.
        "tool_sequence_by_attempt": _compact_json(stage_payload),
        "best_attempt_tool_calls": _as_int(best.get("total_calls")),
        "best_attempt_tool_sequence": "|".join(best.get("tool_sequence") or []),
        "best_attempt_tools_by_agent": _compact_json(best_by_agent),
    }

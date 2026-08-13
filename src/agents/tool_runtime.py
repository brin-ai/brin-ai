"""Runtime mínimo e observável para execução de tools."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, List, Optional

from src.utils.timeout import TimeoutError, timeout_context


_JSON_TOOL_CALL_RE = re.compile(
    r'\{[^{}]*"name"\s*:\s*"([^"]+)"[^{}]*"arguments"\s*:\s*(\{.*?\})[^{}]*\}',
    re.DOTALL,
)


def _looks_like_tool_call_payload(text: str) -> bool:
    lowered = (text or "").lower()
    has_name = '"name"' in lowered or '"tool"' in lowered
    has_args = '"arguments"' in lowered or '"input"' in lowered
    return has_name and has_args


@dataclass(frozen=True)
class ParsedToolCall:
    """Tool call normalizado extraído de texto livre."""

    name: str
    arguments: dict[str, Any]
    raw_payload: str


@dataclass(frozen=True)
class ToolCallTelemetry:
    """Telemetria mínima por execução de tool."""

    tool_name: str
    status: str
    latency_ms: int
    payload_bytes: int
    response_bytes: int = 0
    execution_mode: str = "text_fallback"
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    arguments: Optional[dict[str, Any]] = None
    output_preview: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "tool_name": self.tool_name,
            "status": self.status,
            "latency_ms": self.latency_ms,
            "payload_bytes": self.payload_bytes,
            "response_bytes": self.response_bytes,
            "execution_mode": self.execution_mode,
            "error_type": self.error_type,
            "error_message": self.error_message,
        }
        if self.arguments is not None:
            payload["arguments"] = _json_safe(self.arguments)
        if self.output_preview:
            payload["output_preview"] = self.output_preview
        return payload


@dataclass(frozen=True)
class ToolExecutionResult:
    """Resultado estruturado de uma chamada de tool."""

    tool_name: str
    output: Any
    telemetry: ToolCallTelemetry


class ToolRuntimeError(RuntimeError):
    """Erro base do runtime de tools."""

    error_type = "tool_runtime_error"

    def __init__(self, tool_name: str, message: str, *, raw_payload: str | None = None):
        super().__init__(message)
        self.tool_name = tool_name
        self.raw_payload = raw_payload


class ToolParseError(ToolRuntimeError):
    """Falha ao parsear uma tool call textual."""

    error_type = "tool_parse_error"


class ToolTimeoutError(ToolRuntimeError):
    """Timeout durante execução de tool."""

    error_type = "tool_timeout"


class ToolPermissionDeniedError(ToolRuntimeError):
    """Permissão negada durante execução de tool."""

    error_type = "tool_permission_denied"


class ToolCapabilityMismatchError(ToolRuntimeError):
    """Tool sem contrato executável compatível com o runtime."""

    error_type = "tool_capability_mismatch"


class ToolNotFoundError(ToolRuntimeError):
    """Tool solicitada não registrada no runtime atual."""

    error_type = "tool_not_found"


def _estimate_payload_bytes(payload: Any) -> int:
    try:
        return len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    except Exception:
        return len(str(payload).encode("utf-8"))


def _json_safe(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except Exception:
        return str(value)


def _preview(value: Any, *, limit: int = 1200) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + "...[truncated]"


def build_error_telemetry(
    tool_name: str,
    error: ToolRuntimeError,
    *,
    payload: Any = None,
    execution_mode: str = "text_fallback",
    latency_ms: int = 0,
) -> ToolCallTelemetry:
    """Normaliza falhas do runtime em telemetria estruturada."""

    return ToolCallTelemetry(
        tool_name=tool_name,
        status="failed",
        latency_ms=latency_ms,
        payload_bytes=_estimate_payload_bytes(payload),
        response_bytes=0,
        execution_mode=execution_mode,
        error_type=error.error_type,
        error_message=str(error),
        arguments=_json_safe(payload) if isinstance(payload, dict) else None,
    )


def parse_text_tool_calls(text: str) -> tuple[List[ParsedToolCall], List[ToolParseError]]:
    """Extrai tool calls serializadas como JSON em texto livre."""

    if text is None:
        return [], []
    if not isinstance(text, str):
        text = str(text)

    candidates: List[str] = []
    stripped = text.strip()
    if stripped.startswith("{") and _looks_like_tool_call_payload(stripped):
        candidates.append(stripped)
    for match in _JSON_TOOL_CALL_RE.finditer(text):
        candidates.append(match.group(0))

    parsed_calls: List[ParsedToolCall] = []
    parse_errors: List[ToolParseError] = []
    seen_payloads = set()

    for raw in candidates:
        if raw in seen_payloads:
            continue
        seen_payloads.add(raw)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            try:
                name_match = re.search(r'"name"\s*:\s*"([^"]+)"', raw)
                args_match = re.search(r'"arguments"\s*:\s*(\{[\s\S]*\})', raw)
                if name_match and args_match:
                    payload = {
                        "name": name_match.group(1),
                        "arguments": json.loads(args_match.group(1)),
                    }
                else:
                    raise ToolParseError(
                        "unknown",
                        "Invalid or incomplete tool-call JSON",
                        raw_payload=raw,
                    )
            except ToolParseError as exc:
                parse_errors.append(exc)
                continue
            except Exception:
                parse_errors.append(
                    ToolParseError(
                        "unknown",
                        "Invalid or incomplete tool-call JSON",
                        raw_payload=raw,
                    )
                )
                continue

        name = payload.get("name") or payload.get("tool")
        arguments = payload.get("arguments") or payload.get("input") or {}
        if not name:
            parse_errors.append(
                ToolParseError(
                    "unknown",
                    "Tool call is missing the 'name' field",
                    raw_payload=raw,
                )
            )
            continue
        if not isinstance(arguments, dict):
            parse_errors.append(
                ToolParseError(
                    str(name),
                    "Tool-call arguments must be a JSON object",
                    raw_payload=raw,
                )
            )
            continue

        parsed_calls.append(
            ParsedToolCall(
                name=str(name),
                arguments=arguments,
                raw_payload=raw,
            )
        )

    return parsed_calls, parse_errors


def execute_tool_call(
    tool: Any,
    arguments: dict[str, Any],
    *,
    timeout_seconds: Optional[int] = None,
    execution_mode: str = "text_fallback",
) -> ToolExecutionResult:
    """Executa uma tool com timeout opcional e telemetria estruturada."""

    tool_name = getattr(tool, "name", tool.__class__.__name__)
    if not hasattr(tool, "invoke"):
        raise ToolCapabilityMismatchError(
            tool_name,
            "Tool does not expose an invoke() method compatible with this runtime",
        )

    payload_bytes = _estimate_payload_bytes(arguments)
    started_at = time.perf_counter()
    try:
        if timeout_seconds and timeout_seconds > 0:
            with timeout_context(timeout_seconds):
                output = tool.invoke(arguments)
        else:
            output = tool.invoke(arguments)
    except TimeoutError as exc:
        raise ToolTimeoutError(tool_name, str(exc)) from exc
    except PermissionError as exc:
        raise ToolPermissionDeniedError(tool_name, str(exc)) from exc
    except ToolRuntimeError:
        raise
    except Exception as exc:
        raise ToolRuntimeError(tool_name, str(exc)) from exc

    latency_ms = int((time.perf_counter() - started_at) * 1000)
    response_bytes = _estimate_payload_bytes(output)
    telemetry = ToolCallTelemetry(
        tool_name=tool_name,
        status="success",
        latency_ms=latency_ms,
        payload_bytes=payload_bytes,
        response_bytes=response_bytes,
        execution_mode=execution_mode,
        arguments=_json_safe(arguments),
        output_preview=_preview(output),
    )
    return ToolExecutionResult(tool_name=tool_name, output=output, telemetry=telemetry)

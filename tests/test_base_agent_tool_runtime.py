from types import SimpleNamespace

from src.agents.base_agent import BaseAgent
from src.agents.tool_runtime import (
    ToolPermissionDeniedError,
    execute_tool_call,
    parse_text_tool_calls,
)


class _DummyTool:
    name = "demo_tool"

    def __init__(self):
        self.calls = []

    def invoke(self, arguments):
        self.calls.append(arguments)
        return {"echo": arguments["value"]}


class _PermissionDeniedTool:
    name = "forbidden_tool"

    def invoke(self, _arguments):
        raise PermissionError("operation not permitted")


class _DummyLLM:
    def __init__(self, response: str, *, supports_tools: bool = False):
        self.response = response
        self._brin_capabilities = SimpleNamespace(
            supports_tools=supports_tools,
            supports_json_mode=False,
            supports_prefill_assistant=True,
            max_output_tokens=1024,
        )

    def invoke(self, _messages):
        return SimpleNamespace(content=self.response)


def _stub_create_agent(*_args, **_kwargs):
    return SimpleNamespace(invoke=lambda _input: {"output": ""})


def test_parse_text_tool_calls_extracts_embedded_json():
    text = 'before {"name":"demo_tool","arguments":{"value":7}} after'
    calls, errors = parse_text_tool_calls(text)

    assert errors == []
    assert len(calls) == 1
    assert calls[0].name == "demo_tool"
    assert calls[0].arguments == {"value": 7}


def test_parse_text_tool_calls_ignores_regular_json_payload():
    text = '{"strategy":"Use supertest + chai","warnings":["Avoid duplicate IDs"]}'
    calls, errors = parse_text_tool_calls(text)

    assert calls == []
    assert errors == []


def test_execute_tool_call_returns_success_telemetry():
    tool = _DummyTool()

    result = execute_tool_call(tool, {"value": 5}, timeout_seconds=5)

    assert result.output == {"echo": 5}
    assert result.telemetry.tool_name == "demo_tool"
    assert result.telemetry.status == "success"
    assert result.telemetry.payload_bytes > 0
    assert result.telemetry.response_bytes > 0


def test_execute_tool_call_maps_permission_error():
    tool = _PermissionDeniedTool()

    try:
        execute_tool_call(tool, {"value": 1}, timeout_seconds=5)
        raise AssertionError("expected ToolPermissionDeniedError")
    except ToolPermissionDeniedError as exc:
        assert exc.tool_name == "forbidden_tool"
        assert "operation not permitted" in str(exc)


def test_base_agent_records_tool_runtime_events_for_text_fallback(monkeypatch):
    monkeypatch.setattr("src.agents.base_agent.create_agent", _stub_create_agent)
    tool = _DummyTool()
    agent = BaseAgent(
        llm=_DummyLLM('{"name":"demo_tool","arguments":{"value":9}}'),
        tools=[tool],
        system_prompt="system",
    )

    response = agent.invoke_with_optional_tools("run tool")
    summary = agent.get_tool_runtime_summary()

    assert response == '{"name":"demo_tool","arguments":{"value":9}}'
    assert tool.calls == [{"value": 9}]
    assert summary["total_calls"] == 1
    assert summary["successful_calls"] == 1
    assert summary["failed_calls"] == 0
    assert summary["events"][0]["tool_name"] == "demo_tool"


def test_base_agent_records_failed_tool_runtime_events(monkeypatch):
    monkeypatch.setattr("src.agents.base_agent.create_agent", _stub_create_agent)
    agent = BaseAgent(
        llm=_DummyLLM('{"name":"missing_tool","arguments":{"value":1}}'),
        tools=[],
        system_prompt="system",
    )

    agent.invoke_with_optional_tools("run tool")
    summary = agent.get_tool_runtime_summary()

    assert summary["total_calls"] == 1
    assert summary["successful_calls"] == 0
    assert summary["failed_calls"] == 1
    assert summary["events"][0]["error_type"] == "tool_not_found"


def test_base_agent_records_parse_failures_as_telemetry(monkeypatch):
    monkeypatch.setattr("src.agents.base_agent.create_agent", _stub_create_agent)
    agent = BaseAgent(
        llm=_DummyLLM('{"name":"demo_tool","arguments":'),
        tools=[],
        system_prompt="system",
    )

    agent.invoke_with_optional_tools("broken tool json")
    summary = agent.get_tool_runtime_summary()

    assert summary["total_calls"] == 1
    assert summary["failed_calls"] == 1
    assert summary["events"][0]["error_type"] == "tool_parse_error"


def test_base_agent_does_not_treat_planning_json_as_tool_call(monkeypatch):
    monkeypatch.setattr("src.agents.base_agent.create_agent", _stub_create_agent)
    agent = BaseAgent(
        llm=_DummyLLM('{"strategy":"Use project helpers","warnings":["Keep imports minimal"]}'),
        tools=[_DummyTool()],
        system_prompt="system",
    )

    response = agent.invoke_with_optional_tools("plan")
    summary = agent.get_tool_runtime_summary()

    assert response.startswith('{"strategy"')
    assert summary["total_calls"] == 0
    assert summary["failed_calls"] == 0

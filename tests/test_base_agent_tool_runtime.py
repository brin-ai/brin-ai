from types import SimpleNamespace
from contextlib import contextmanager

from langchain_core.messages import AIMessage, ToolMessage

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
    def __init__(
        self,
        response: str,
        *,
        supports_tools: bool = False,
        response_metadata=None,
        usage_metadata=None,
    ):
        self.response = response
        self.response_metadata = response_metadata or {}
        self.usage_metadata = usage_metadata or {}
        self._brin_capabilities = SimpleNamespace(
            supports_tools=supports_tools,
            supports_json_mode=False,
            supports_prefill_assistant=True,
        )

    def invoke(self, _messages):
        return SimpleNamespace(
            content=self.response,
            response_metadata=self.response_metadata,
            usage_metadata=self.usage_metadata,
        )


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


def test_base_agent_prefers_agentic_invoke_when_native_tools_available(monkeypatch):
    observed = []

    def _agentic_create_agent(*_args, **_kwargs):
        return SimpleNamespace(
            invoke=lambda input_data, config=None: observed.append((input_data, config)) or {"output": "agentic ok"}
        )

    monkeypatch.setattr("src.agents.base_agent.create_agent", _agentic_create_agent)
    agent = BaseAgent(
        llm=_DummyLLM("direct fallback", supports_tools=True),
        tools=[_DummyTool()],
        system_prompt="system",
    )

    response = agent.invoke_agentic_or_direct("use tools if needed")

    assert response == "agentic ok"
    assert agent.last_invoke_mode == "agentic_tool_loop"
    assert observed[0][0] == {"input": "use tools if needed"}


def test_base_agent_records_native_tool_arguments_and_status(monkeypatch):
    def _agentic_create_agent(*_args, **_kwargs):
        return SimpleNamespace(
            invoke=lambda input_data, config=None: {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "demo_tool",
                                "args": {"value": 11},
                                "id": "call_1",
                            }
                        ],
                    ),
                    ToolMessage(
                        content='{"echo":{"value":11}}',
                        name="demo_tool",
                        tool_call_id="call_1",
                    ),
                    AIMessage(content="agentic ok"),
                ]
            }
        )

    monkeypatch.setattr("src.agents.base_agent.create_agent", _agentic_create_agent)
    agent = BaseAgent(
        llm=_DummyLLM("direct fallback", supports_tools=True),
        tools=[_DummyTool()],
        system_prompt="system",
    )

    response = agent.invoke_agentic_or_direct("use tools if needed")
    summary = agent.get_tool_runtime_summary()

    assert response == "agentic ok"
    assert summary["total_calls"] == 1
    assert summary["successful_calls"] == 1
    assert summary["events"][0]["tool_name"] == "demo_tool"
    assert summary["events"][0]["execution_mode"] == "native_agent"
    assert summary["events"][0]["payload_bytes"] > 2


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


def test_base_agent_exposes_langgraph_runtime_summary(monkeypatch):
    monkeypatch.setattr("src.agents.base_agent.create_agent", _stub_create_agent)
    agent = BaseAgent(
        llm=_DummyLLM("ok"),
        tools=[_DummyTool()],
        system_prompt="system",
        use_memory=True,
    )

    summary = agent.get_agent_runtime_summary()
    memory = agent.get_memory_summary()

    assert summary["backend"] == "langgraph"
    assert summary["native_tools_enabled"] is False
    assert summary["checkpointer_enabled"] is True
    assert memory["checkpointer_enabled"] is True
    assert memory["thread_id"]


def test_base_agent_clear_memory_rotates_langgraph_thread_id(monkeypatch):
    monkeypatch.setattr("src.agents.base_agent.create_agent", _stub_create_agent)
    agent = BaseAgent(
        llm=_DummyLLM("ok"),
        tools=[],
        system_prompt="system",
        use_memory=True,
    )
    previous_thread_id = agent.get_memory_summary()["thread_id"]

    agent.clear_memory()

    current_thread_id = agent.get_memory_summary()["thread_id"]
    assert current_thread_id != previous_thread_id


def test_base_agent_clear_memory_records_context_reset_event(monkeypatch):
    monkeypatch.setattr("src.agents.base_agent.create_agent", _stub_create_agent)
    agent = BaseAgent(
        llm=_DummyLLM("ok"),
        tools=[],
        system_prompt="system",
        use_memory=True,
    )
    agent.memory.add_user_message("hello")
    agent.memory.add_assistant_message("world")

    agent.clear_memory(reason="unit_test_reset", emit_log=False)
    summary = agent.consume_context_reset_summary()

    assert summary["reset_count"] == 1
    assert summary["events"][0]["reason"] == "unit_test_reset"
    assert summary["events"][0]["interaction_count_before"] == 1
    assert summary["events"][0]["interaction_count_after"] == 0


def test_base_agent_records_prompt_responses(monkeypatch):
    monkeypatch.setattr("src.agents.base_agent.create_agent", _stub_create_agent)
    agent = BaseAgent(
        llm=_DummyLLM("ok"),
        tools=[],
        system_prompt="system",
    )

    artifact_id = agent.record_prompt_artifact(
        kind="generation",
        system_prompt="system",
        user_prompt="write code",
    )
    agent.record_prompt_response(artifact_id, "class Example {}")

    artifacts = agent.consume_prompt_artifacts()
    assert len(artifacts) == 1
    assert artifacts[0]["response_text"] == "class Example {}"
    assert artifacts[0]["response_chars"] == len("class Example {}")


def test_base_agent_direct_llm_fallback_honors_timeout(monkeypatch):
    monkeypatch.setattr("src.agents.base_agent.create_agent", _stub_create_agent)
    observed = []

    @contextmanager
    def _fake_timeout_context(seconds, use_signal=True):
        observed.append((seconds, use_signal))
        yield

    monkeypatch.setattr("src.agents.base_agent.timeout_context", _fake_timeout_context)
    agent = BaseAgent(
        llm=_DummyLLM("ok"),
        tools=[],
        system_prompt="system",
        timeout_seconds=7,
    )

    response = agent.invoke_with_optional_tools("write code")

    assert response == "ok"
    assert observed == [(7, True)]


def test_base_agent_attaches_prompt_tool_results_to_artifact(monkeypatch):
    monkeypatch.setattr("src.agents.base_agent.create_agent", _stub_create_agent)
    tool = _DummyTool()
    agent = BaseAgent(
        llm=_DummyLLM("ok"),
        tools=[tool],
        system_prompt="system",
    )

    agent.invoke_registered_tool(tool, {"value": 7})
    artifact_id = agent.record_prompt_artifact(
        kind="generation",
        system_prompt="system",
        user_prompt="write code",
    )
    agent.record_prompt_response(artifact_id, "ok")

    artifacts = agent.consume_prompt_artifacts()
    assert artifacts[0]["tool_results"]["demo_tool"]["arguments"] == {"value": 7}
    assert artifacts[0]["tool_results"]["demo_tool"]["output"] == {"echo": 7}


def test_base_agent_attaches_llm_usage_and_cost_to_prompt_artifact(monkeypatch):
    monkeypatch.setattr("src.agents.base_agent.create_agent", _stub_create_agent)
    agent = BaseAgent(
        llm=_DummyLLM(
            "ok",
            response_metadata={
                "id": "gen-test",
                "model": "openai/gpt-5-mini",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 4,
                    "total_tokens": 14,
                    "cost": 0.00021,
                },
            },
        ),
        tools=[],
        system_prompt="system",
    )

    artifact_id = agent.record_prompt_artifact(
        kind="generation",
        system_prompt="system",
        user_prompt="write code",
    )
    raw = agent._invoke_llm_messages([])
    agent.record_prompt_response(artifact_id, raw.content)

    artifacts = agent.consume_prompt_artifacts()
    usage = artifacts[0]["llm_usage"]
    assert usage["generation_id"] == "gen-test"
    assert usage["prompt_tokens"] == 10
    assert usage["completion_tokens"] == 4
    assert usage["cost_usd"] == 0.00021
    assert artifacts[0]["cost"]["amount_usd"] == 0.00021
    assert artifacts[0]["response_metadata"]["llm_usage"]["total_tokens"] == 14

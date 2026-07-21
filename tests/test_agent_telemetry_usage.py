"""Captura de usage do ReAct: soma de TODOS os passos de LLM (não só o último).

Requer langchain_core (roda no Linux/WSL, não no check de sintaxe do Windows).
Regressão para a subcontagem de tokens: antes `usage_from_result` lia só a última
AIMessage, perdendo os passos intermediários (tool calls) da trajetória ReAct.
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agents import agent_telemetry as telem


def _ai(prompt: int, completion: int, cost: float | None = None) -> AIMessage:
    token_usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    if cost is not None:
        token_usage["cost"] = cost
    return AIMessage(
        content="x",
        response_metadata={"token_usage": token_usage, "model_name": "openai/gpt-5-mini"},
    )


class _LLM:
    _brin_provider = "openrouter"
    _brin_model_name = "openai/gpt-5-mini"


def test_sum_usages_adds_tokens_and_cost():
    a = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
         "cached_tokens": 40, "reasoning_tokens": 5, "cost_usd": 0.001,
         "cost_available": True, "cost_source": "usage.cost"}
    b = {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220,
         "cached_tokens": 80, "reasoning_tokens": 8, "cost_usd": 0.002,
         "cost_available": True, "cost_source": "usage.cost"}
    s = telem._sum_usages([a, b])
    assert s["prompt_tokens"] == 300
    assert s["completion_tokens"] == 30
    assert s["total_tokens"] == 330
    assert s["cached_tokens"] == 120
    assert s["reasoning_tokens"] == 13
    assert abs(s["cost_usd"] - 0.003) < 1e-9
    assert s["cost_available"] is True
    assert s["react_calls"] == 2


def test_usage_from_result_sums_all_react_steps(monkeypatch):
    monkeypatch.setenv("BRIN_OPENROUTER_GENERATION_LOOKUP", "0")  # sem rede
    # 3 chamadas de LLM (2 tool-steps + final). Antes só a última (2000/400) contava.
    result = {"messages": [
        HumanMessage(content="task"),
        _ai(1000, 50),
        ToolMessage(content="obs1", tool_call_id="t1"),
        _ai(1500, 60),
        ToolMessage(content="obs2", tool_call_id="t2"),
        _ai(2000, 400),
    ]}
    u = telem.usage_from_result(result, llm=_LLM())
    assert u["prompt_tokens"] == 4500       # 1000+1500+2000
    assert u["completion_tokens"] == 510    # 50+60+400
    assert u.get("react_calls") == 3


def test_usage_from_result_sums_cost_from_response(monkeypatch):
    monkeypatch.setenv("BRIN_OPENROUTER_GENERATION_LOOKUP", "0")
    # custo REAL vem da resposta (usage.cost) — soma entre os passos.
    result = {"messages": [
        HumanMessage(content="task"),
        _ai(1000, 50, cost=0.0012),
        ToolMessage(content="obs", tool_call_id="t1"),
        _ai(2000, 400, cost=0.0034),
    ]}
    u = telem.usage_from_result(result, llm=_LLM())
    assert u["prompt_tokens"] == 3000
    assert u["cost_available"] is True
    assert abs(u["cost_usd"] - 0.0046) < 1e-9


def test_usage_from_result_single_call_unchanged(monkeypatch):
    monkeypatch.setenv("BRIN_OPENROUTER_GENERATION_LOOKUP", "0")
    result = {"messages": [HumanMessage(content="t"), _ai(1200, 300)]}
    u = telem.usage_from_result(result, llm=_LLM())
    assert u["prompt_tokens"] == 1200
    assert u["completion_tokens"] == 300


def test_usage_from_result_empty_when_no_ai(monkeypatch):
    monkeypatch.setenv("BRIN_OPENROUTER_GENERATION_LOOKUP", "0")
    assert telem.usage_from_result({"messages": [HumanMessage(content="t")]}, llm=_LLM()) == {}

from dataclasses import dataclass

from src.agents.planning_agent import PlanningAgent


@dataclass
class _DummyInfo:
    language: str = "ruby"
    variant: str = "ruby"


class _Resp:
    def __init__(self, content: str):
        self.content = content


class _SeqLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        idx = min(self.calls - 1, len(self._responses) - 1)
        return _Resp(self._responses[idx])


def _agent_with_llm(llm) -> PlanningAgent:
    # Evita inicializar BaseAgent/create_agent: vamos testar apenas _ask_llm_for_strategy
    agent = PlanningAgent.__new__(PlanningAgent)
    agent.llm = llm
    return agent


def test_planning_retries_when_llm_asks_for_context():
    llm = _SeqLLM([
        '{"strategy":"I am ready to analyze the project details provided in the next message.","warnings":[]}',
        '{"strategy":"Use rspec + cucumber steps and reuse project helpers for setup.","warnings":["Avoid duplicate require statements"]}',
    ])
    agent = _agent_with_llm(llm)

    strategy, warnings = agent._ask_llm_for_strategy(
        info=_DummyInfo(),
        feature_content="Feature: A\n Scenario: B",
        scenario_name="B",
        steps=["Given x", "When y", "Then z"],
        lang_context="## Linguagem\nruby",
        deps_context="## Dependências\nrspec,cucumber",
        system_code="_Nenhum arquivo de sistema_",
        project_knowledge=None,
    )

    assert llm.calls == 2
    assert "next message" not in strategy.lower()
    assert "rspec" in strategy.lower()
    assert warnings == ["Avoid duplicate require statements"]


def test_planning_falls_back_when_handshake_persists():
    llm = _SeqLLM([
        '{"strategy":"Please provide the project context in the next message.","warnings":[]}',
        '{"strategy":"I am ready to analyze once context is received.","warnings":[]}',
    ])
    agent = _agent_with_llm(llm)

    strategy, warnings = agent._ask_llm_for_strategy(
        info=_DummyInfo(),
        feature_content="Feature: A\n Scenario: B",
        scenario_name="B",
        steps=["Given x", "When y"],
        lang_context="## Linguagem\nruby",
        deps_context="## Dependências\ncapybara",
        system_code="_Nenhum arquivo de sistema_",
        project_knowledge=None,
    )

    assert llm.calls == 2
    assert "implemente todos os 2 steps" in strategy.lower()
    assert any("require_relative" in w.lower() for w in warnings)

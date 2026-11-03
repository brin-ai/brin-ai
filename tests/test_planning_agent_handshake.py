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
        self.last_prompt = None

    def invoke(self, messages):
        self.calls += 1
        if messages:
            self.last_prompt = getattr(messages[-1], "content", str(messages[-1]))
        idx = min(self.calls - 1, len(self._responses) - 1)
        return _Resp(self._responses[idx])


class _FakeGraph:
    """Grafo create_agent falso: delega ao _SeqLLM e devolve {"messages": [AIMessage]}."""
    def __init__(self, llm):
        self.llm = llm

    def invoke(self, payload, config=None):
        from langchain_core.messages import AIMessage
        resp = self.llm.invoke(payload["messages"])
        return {"messages": [AIMessage(content=resp.content)]}


def _agent_with_llm(llm) -> PlanningAgent:
    # A invocação agora passa por um grafo create_agent. Injetamos um grafo FALSO;
    # a lógica testada (parse de JSON, retry de handshake, compactação) é a mesma.
    agent = PlanningAgent.__new__(PlanningAgent)
    agent.llm = llm
    agent.thread_id = "test"
    agent._tool_events = []
    agent._prompt_artifacts = []
    agent._agent = _FakeGraph(llm)
    agent._ensure_agent = lambda system_prompt: None
    return agent


def test_planning_invoke_returns_model_response_via_create_agent():
    llm = _SeqLLM([
        '{"strategy":"Use direct chat response","warnings":[]}',
    ])
    agent = _agent_with_llm(llm)

    raw = agent._invoke_planning_llm("Project context here")

    assert llm.calls == 1
    assert "direct chat response" in raw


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
        snapshot_path="/tmp/project",
        target_file="/tmp/project/features/step_definitions/demo_steps.rb",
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
        snapshot_path="/tmp/project",
        target_file="/tmp/project/features/step_definitions/demo_steps.rb",
        steps=["Given x", "When y"],
        lang_context="## Linguagem\nruby",
        deps_context="## Dependências\ncapybara",
        system_code="_Nenhum arquivo de sistema_",
        project_knowledge=None,
    )

    assert llm.calls == 2
    assert "implemente todos os 2 steps" in strategy.lower()
    assert any("require_relative" in w.lower() for w in warnings)


def test_planning_falls_back_when_model_claims_feature_context_is_missing():
    llm = _SeqLLM([
        '{"strategy":"No BDD scenario provided in context - unable to generate implementation approach","warnings":["Missing feature_content and scenario_name in request - cannot analyze BDD scenario"]}',
        '{"strategy":"No BDD scenario provided in context - unable to generate implementation approach","warnings":["Unable to determine focal context without scenario details"]}',
    ])
    agent = _agent_with_llm(llm)

    strategy, warnings = agent._ask_llm_for_strategy(
        info=_DummyInfo(),
        feature_content="Feature: A\n Scenario: B",
        scenario_name="B",
        snapshot_path="/tmp/project",
        target_file="/tmp/project/features/step_definitions/demo_steps.rb",
        steps=["Given x", "When y"],
        lang_context="## Linguagem\nruby",
        deps_context="## Dependências\ncapybara",
        system_code="_Nenhum arquivo de sistema_",
        project_knowledge=None,
    )

    assert llm.calls == 2
    assert "implemente todos os 2 steps" in strategy.lower()
    assert any("require_relative" in w.lower() for w in warnings)


def test_planning_compacts_large_prompt_sections():
    llm = _SeqLLM([
        '{"strategy":"Use the target scenario steps and the available dependencies.","warnings":[]}',
    ])
    agent = _agent_with_llm(llm)

    huge_feature = "Feature: Big\n" + "\n".join(f"  Scenario: S{i}\n    Given step {i}" for i in range(400))
    huge_deps = "## Dependências\n" + "\n".join(f"  - dep_{i}" for i in range(600))
    huge_system = "\n".join(f"export const v{i} = {i};" for i in range(400))

    strategy, warnings = agent._ask_llm_for_strategy(
        info=_DummyInfo(),
        feature_content=huge_feature,
        scenario_name="S399",
        snapshot_path="/tmp/project",
        target_file="/tmp/project/features/step_definitions/demo_steps.rb",
        steps=["Given x", "When y", "Then z"],
        lang_context="## Linguagem\nruby",
        deps_context=huge_deps,
        system_code=huge_system,
        project_knowledge=None,
    )

    assert "available dependencies" in strategy.lower()
    assert warnings == []
    assert llm.last_prompt is not None
    assert len(llm.last_prompt) < len(huge_feature) + len(huge_deps) + len(huge_system)
    assert "[truncated" in llm.last_prompt

from types import SimpleNamespace

import pytest

from src.agents.steps_agent import StepsAgent
from src.agents.unified_steps_agent import UnifiedStepsAgent


def _plan():
    return SimpleNamespace(
        language="nodejs",
        file_extension=".ts",
        steps_to_implement=[
            "Given I am authenticated",
            "When I submit login",
            "Then I should see dashboard",
        ],
    )


def test_steps_agent_uses_relaxed_fallback_when_unified_fails(monkeypatch):
    def _raise_unified(*_args, **_kwargs):
        raise ValueError("código suspeito/curto (0 step(s), mínimo esperado 3)")

    monkeypatch.setattr(UnifiedStepsAgent, "generate", _raise_unified)

    agent = StepsAgent.__new__(StepsAgent)
    agent.invoke_with_optional_tools = lambda **_kwargs: (
        "<BEGIN_CODE>\n"
        "Given('I am authenticated', async function () { this.user = { id: 1 }; });\n"
        "When('I submit login', async function () { this.response = { status: 200 }; });\n"
        "Then('I should see dashboard', async function () { return this.response.status === 200; });\n"
        "<END_CODE>"
    )
    agent._validate_generated_code = lambda *_args, **_kwargs: None

    generated = StepsAgent.generate(agent, _plan(), rag_context=None)
    assert "Given('I am authenticated'" in generated
    assert "Then('I should see dashboard'" in generated


def test_steps_agent_re_raises_when_relaxed_fallback_is_still_invalid(monkeypatch):
    def _raise_unified(*_args, **_kwargs):
        raise ValueError("código suspeito/curto (0 step(s), mínimo esperado 3)")

    monkeypatch.setattr(UnifiedStepsAgent, "generate", _raise_unified)

    agent = StepsAgent.__new__(StepsAgent)
    agent.invoke_with_optional_tools = lambda **_kwargs: (
        "<BEGIN_CODE>\n"
        "import { Given, When, Then } from '@cucumber/cucumber';\n"
        "const baseUrl = 'http://localhost:3000';\n"
        "<END_CODE>"
    )
    agent._validate_generated_code = lambda *_args, **_kwargs: None

    with pytest.raises(ValueError, match="código suspeito/curto"):
        StepsAgent.generate(agent, _plan(), rag_context=None)


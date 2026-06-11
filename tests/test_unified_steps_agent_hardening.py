from types import SimpleNamespace

from src.agents.unified_steps_agent import UnifiedStepsAgent


def _agent() -> UnifiedStepsAgent:
    return UnifiedStepsAgent.__new__(UnifiedStepsAgent)


def test_count_step_definitions_supports_define_step():
    code = "defineStep('I do something', async function () { return true; });"
    assert _agent()._count_step_definitions(code, "typescript") == 1


def test_count_step_definitions_supports_ruby_do_syntax_variants():
    code = """
Given /^I am signed in$/ do
end

When "I follow Edit" do
end

Then (/^I should see success$/) do
end
    """.strip()
    assert _agent()._count_step_definitions(code, "ruby") == 3


def test_count_covered_expected_steps_supports_ruby_patterns():
    plan = SimpleNamespace(
        steps_to_implement=[
            "Given I am signed in as a superadmin",
            "And I visit the home page",
            'When I follow "About Us"',
            'Then I should see a link with text "Edit"',
            'And I follow "Edit"',
            'Then I should be on the edit page for "about"',
        ]
    )
    code = """
Given /^I am signed in as a superadmin$/ do
end

And /^I visit the home page$/ do
end

When /^I follow "(.*?)"$/ do |link|
end

Then /^I should see a link with text "(.*?)"$/ do |text|
end

And /^I follow "(.*?)"$/ do |link|
end

Then /^I should be on the edit page for "(.*?)"$/ do |page|
end
""".strip()
    assert _agent()._count_covered_expected_steps(code, "ruby", plan) == 6


def test_ensure_generation_rejects_import_only_output():
    plan = SimpleNamespace(
        steps_to_implement=[
            "Given I am authenticated",
            "When I request /users",
            "Then I should receive status 200",
        ]
    )
    code = "\n".join(
        [
            "import { Given, When, Then } from '@cucumber/cucumber';",
            "import request from 'supertest';",
            "import { expect } from 'chai';",
            "",
            "const baseUrl = process.env.BASE_URL || 'http://localhost:3000';",
        ]
    )

    try:
        _agent()._ensure_generation_not_truncated(code, "typescript", plan)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "0 step(s)" in str(e)
        assert "esperado 3" in str(e)


def test_ensure_generation_accepts_step_mentions_when_pattern_is_nonstandard():
    plan = SimpleNamespace(
        steps_to_implement=[
            "Given user has valid credentials",
            "When user submits login",
            "Then user sees dashboard",
        ]
    )
    code = """
import { defineStep } from '@cucumber/cucumber';
defineStep('user has valid credentials', async function () { this.user = { id: 1 }; });
defineStep('user submits login', async function () { this.response = { status: 200 }; });
defineStep('user sees dashboard', async function () { return this.response.status === 200; });
""".strip()

    _agent()._ensure_generation_not_truncated(code, "typescript", plan)


def test_ensure_generation_accepts_full_output_even_if_step_counter_underestimates():
    plan = SimpleNamespace(
        steps_to_implement=[
            "Given a POST request to {string} with body",
            "Then the response status code should be {int}",
            "Then the response body should be empty",
        ]
    )
    code = """
import { Given, Then } from '@cucumber/cucumber';
import request from 'supertest';
import { expect } from 'chai';

const baseUrl = process.env.BASE_URL || 'http://localhost:3000';

Given('a POST request to {string} with body', async function (path: string, docString: string) {
  this.response = await request(baseUrl).post(path).send(JSON.parse(docString));
});

Then('the response status code should be {int}', function (statusCode: number) {
  expect(this.response.status).to.equal(statusCode);
});

Then('the response body should be empty', function () {
  expect(this.response.body).to.deep.equal({});
});
""".strip()

    _agent()._ensure_generation_not_truncated(code, "typescript", plan)


def test_unified_steps_agent_uses_relaxed_fallback_when_generation_gate_fails(monkeypatch):
    plan = SimpleNamespace(
        language="typescript",
        steps_to_implement=[
            "Given I am authenticated",
            "When I submit login",
            "Then I should see dashboard",
        ],
    )
    agent = _agent()
    agent.invoke_with_optional_tools = lambda **_kwargs: (
        "<BEGIN_CODE>\n"
        "Given('I am authenticated', async function () { this.user = { id: 1 }; });\n"
        "When('I submit login', async function () { this.response = { status: 200 }; });\n"
        "Then('I should see dashboard', async function () { return this.response.status === 200; });\n"
        "<END_CODE>"
    )
    agent._validate_generated_code = lambda *_args, **_kwargs: None

    generated = agent._generate_relaxed_fallback(
        plan,
        "typescript",
        rag_context=None,
        primary_error="código suspeito/curto (0 step(s), mínimo esperado 3)",
    )

    assert "Given('I am authenticated'" in generated
    assert "Then('I should see dashboard'" in generated


def test_unified_steps_agent_relaxed_fallback_synthesizes_steps_when_llm_returns_no_code():
    plan = SimpleNamespace(
        language="typescript",
        steps_to_implement=[
            "Given I am authenticated",
            "When I submit login",
            "Then I should see dashboard",
        ],
    )
    agent = _agent()
    agent.invoke_with_optional_tools = lambda **_kwargs: "I cannot help with that."
    agent._validate_generated_code = lambda *_args, **_kwargs: None

    generated = agent._generate_relaxed_fallback(
        plan,
        "typescript",
        rag_context=None,
        primary_error="modelo retornou texto conversacional ao invés de código",
    )

    assert generated is not None
    assert _agent()._count_step_definitions(generated, "typescript") == 3
    assert 'Given("I am authenticated"' in generated
    assert 'When("I submit login"' in generated
    assert 'Then("I should see dashboard"' in generated


def test_validate_generated_code_does_not_block_on_syntax_errors_anymore():
    plan = SimpleNamespace(
        steps_to_implement=["Given I am authenticated"],
    )
    code = """
import { Given } from '@cucumber/cucumber';

Given('I am authenticated', async function () {
  this.user = { id: 1 };
""".strip()

    _agent()._validate_generated_code(code, "typescript", plan)


def test_validate_generated_code_does_not_block_on_step_coverage_mismatch_anymore():
    plan = SimpleNamespace(
        steps_to_implement=["Given I am authenticated"],
    )
    code = """
import { Given } from '@cucumber/cucumber';

Given('I am anonymous', async function () {
  this.user = null;
});
""".strip()

    _agent()._validate_generated_code(code, "typescript", plan)


def test_validate_generated_code_still_blocks_on_language_contamination():
    plan = SimpleNamespace(
        steps_to_implement=["Given I am authenticated"],
    )
    code = """
import { Given } from '@cucumber/cucumber';

Given('I am authenticated', async function () {
  this.user = { id: 1 };
});
""".strip()

    try:
        _agent()._validate_generated_code(code, "ruby", plan)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "linguagem incorreta" in str(e)


def test_ensure_generation_requires_exact_step_count():
    plan = SimpleNamespace(
        steps_to_implement=[
            "Given I am authenticated",
            "When I submit login",
            "Then I should see dashboard",
        ]
    )
    code = """
import { Given, When, Then, And } from '@cucumber/cucumber';

Given('I am authenticated', async function () {});
When('I submit login', async function () {});
Then('I should see dashboard', async function () {});
And('I should see audit log', async function () {});
""".strip()

    try:
        _agent()._ensure_generation_not_truncated(code, "typescript", plan)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "4 step(s) detectados" in str(e)
        assert "3 cobertos" in str(e)

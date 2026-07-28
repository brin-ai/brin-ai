from types import SimpleNamespace

from src.agents.unified_steps_agent import UnifiedStepsAgent
from src.core.project_analyzer import ProjectKnowledge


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


def test_build_ruby_prefill_defaults_to_only_frozen_string_literal_header():
    plan = SimpleNamespace(snapshot_path="/tmp/repo", project_knowledge=None)

    prefill = _agent()._build_ruby_prefill(plan, http_lib="", assertion_lib="rspec")
    lines = prefill.strip().splitlines()

    assert lines[0] == "# frozen_string_literal: true"
    assert "require 'net/http'" not in lines
    assert "require 'json'" not in lines
    assert "require 'rspec/expectations'" not in lines


def test_ruby_prompt_warns_against_db_namespace_and_invented_main_content():
    rules = UnifiedStepsAgent.LANGUAGE_RULES["ruby"]

    assert "Db::" in rules
    assert "ActiveRecord models" in rules
    assert "#main-content" in rules
    assert "section#main" in rules


def test_unified_system_prompt_is_language_specific():
    agent = _agent()
    ts_prompt = agent._build_system_prompt("typescript", [])
    ruby_prompt = agent._build_system_prompt("ruby", [])

    assert "Cucumber.js / TypeScript" in ts_prompt
    assert "hardcoded dummy bearer tokens" in ts_prompt
    assert "RuboCop" not in ts_prompt
    assert "Capybara" not in ts_prompt

    assert "Cucumber / Ruby" in ruby_prompt
    assert "RuboCop" in ruby_prompt
    assert "Capybara" in ruby_prompt
    assert "hardcoded dummy bearer tokens" not in ruby_prompt
    assert "local arrays" not in ruby_prompt


def test_build_ruby_prefill_preserves_project_header_and_require_relative():
    plan = SimpleNamespace(
        snapshot_path="/tmp/repo",
        project_knowledge=ProjectKnowledge(
            repository="repo",
            language="ruby",
            common_imports=[
                "require_relative '../support/api_helpers'",
                "require 'json'",
                "# frozen_string_literal: true",
            ],
        ),
    )

    prefill = _agent()._build_ruby_prefill(plan, http_lib="httparty", assertion_lib="rspec")
    lines = prefill.strip().splitlines()

    assert lines[0] == "# frozen_string_literal: true"
    assert lines.count("# frozen_string_literal: true") == 1
    assert "require_relative '../support/api_helpers'" in lines
    assert "require 'json'" in lines


def test_clean_response_preserves_ruby_frozen_string_literal_header():
    response = """
Aqui está o arquivo solicitado:

# frozen_string_literal: true
require 'json'

Given(/^I am signed in$/) do
end
""".strip()

    cleaned = _agent()._clean_response(response, "ruby")
    lines = cleaned.splitlines()

    assert lines[0] == "# frozen_string_literal: true"
    assert "require 'json'" in cleaned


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


def test_ensure_generation_reports_overlapping_page_step_patterns():
    plan = SimpleNamespace(
        steps_to_implement=[
            "Then I should be on the password reset page",
            "Then I should be on the <page>",
        ],
        steps_present_in_target_file=[],
    )
    code = """
Then(/^I should be on the password reset page$/) do
end

Then(/^I should be on the (.+)$/) do |page_name|
end
""".strip()

    try:
        _agent()._ensure_generation_not_truncated(code, "ruby", plan)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        message = str(e)
        assert "password reset page" in message
        assert "I should be on the (.+)" in message
        assert "(?!password reset page)" in message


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
    agent._invoke_generation_llm = lambda *_args, **_kwargs: (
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


def test_unified_steps_agent_relaxed_fallback_rejects_no_code_instead_of_synthesizing_stubs():
    plan = SimpleNamespace(
        language="typescript",
        steps_to_implement=[
            "Given I am authenticated",
            "When I submit login",
            "Then I should see dashboard",
        ],
    )
    agent = _agent()
    agent._invoke_generation_llm = lambda *_args, **_kwargs: "I cannot help with that."
    agent._validate_generated_code = lambda *_args, **_kwargs: None

    generated = agent._generate_relaxed_fallback(
        plan,
        "typescript",
        rag_context=None,
        primary_error="modelo retornou texto conversacional ao invés de código",
    )

    assert generated is None


def test_unified_steps_agent_relaxed_fallback_discards_conversational_template():
    plan = SimpleNamespace(
        language="typescript",
        steps_to_implement=[
            'Given an existing "book" with id "9a6e0804"',
            'Then the response body will be an array containing [DocString]',
            'Then the response body will be an array containing [DocString]',
        ],
    )
    agent = _agent()
    agent._invoke_generation_llm = lambda *_args, **_kwargs: """
I can generate TypeScript step definitions for your Gherkin feature.

Before I generate code, please paste the feature file.

import { Given, Then } from '@cucumber/cucumber';
Given('a generic request exists', function () {});
Then('the response status should be {int}', function () {});
""".strip()
    agent._validate_generated_code = lambda *_args, **_kwargs: None

    generated = agent._generate_relaxed_fallback(
        plan,
        "typescript",
        rag_context=None,
        primary_error="modelo retornou texto conversacional ao invés de código",
    )

    assert generated is None


def test_ensure_generation_rejects_empty_step_bodies():
    plan = SimpleNamespace(
        steps_to_implement=[
            "Given I am authenticated",
            "When I submit login",
            "Then I should see dashboard",
        ],
    )
    code = """
import { Given, When, Then } from '@cucumber/cucumber';

Given('I am authenticated', async function () {
});
When('I submit login', async function () {
  // TODO implemented later
});
Then('I should see dashboard', async function () {
  return true;
});
""".strip()

    try:
        _agent()._ensure_generation_not_truncated(code, "typescript", plan)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "sem implementação executável" in str(exc)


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


def test_build_java_prefill_uses_target_file_class_name():
    plan = SimpleNamespace(
        target_file="/tmp/code/src/test/java/org/example/BiddingFeature.java",
    )

    prefill = _agent()._build_java_prefill(plan, http_lib="httpclient", assertion_lib="junit5")

    assert "package org.example;" in prefill
    assert "public class BiddingFeature {" in prefill
    assert "localhost:3000" not in prefill


def test_build_java_prefill_uses_junit4_assertions_when_detected():
    plan = SimpleNamespace(
        target_file="/tmp/code/src/test/java/org/example/BiddingFeature.java",
        project_knowledge=None,
    )

    prefill = _agent()._build_java_prefill(plan, http_lib="httpclient", assertion_lib="junit4")

    assert "import static org.junit.Assert.*;" in prefill
    assert "org.junit.jupiter.api.Assertions" not in prefill


def test_clean_response_preserves_java_package_declaration():
    response = """
Aqui está o arquivo solicitado:

package org.example;

import io.cucumber.java.en.Given;

public class BiddingFeature {
    @Given("bidding is enabled")
    public void biddingIsEnabled() {
    }
}
""".strip()

    cleaned = _agent()._clean_response(response, "java")

    assert cleaned.splitlines()[0] == "package org.example;"
    assert "public class BiddingFeature {" in cleaned


def test_build_user_prompt_includes_strategy_warnings_and_codebase_context():
    plan = SimpleNamespace(
        language="nodejs",
        file_extension=".ts",
        scenario_name="list books",
        steps_to_implement=["Given a book exists", "When I request /books", "Then I receive 200"],
        deps_context="supertest\nchai",
        lang_context="Node.js TypeScript",
        memory_context="Avoid fake auth tokens.",
        target_file="/tmp/features/step_definitions/books.steps.ts",
        strategy="Use EnvironmentArranger and PayloadFactory to create fixtures before the request.",
        warnings=["Match IDs from the feature exactly.", "Reuse supertest against ApiApp.httpServer."],
        system_code_summary="export class ApiApp {}",
        feature_content="Feature: Books",
        codebase_context="RELATED PROJECT EXAMPLES:\n# Related example from tests/helpers/PayloadFactory.ts:",
        project_knowledge=ProjectKnowledge(
            repository="repo",
            language="nodejs",
            common_imports=[
                "import { Given, When, Then } from '@cucumber/cucumber';",
                "import request from 'supertest';",
            ],
            available_utilities={"PayloadFactory.getPayload": "getPayload(entity, id) [tests/helpers/PayloadFactory.ts]"},
            http_client="supertest",
            assertion_library="chai",
        ),
    )

    prompt = _agent()._build_user_prompt(
        plan,
        language="typescript",
        http_lib="supertest",
        assertion_lib="chai",
        rag_context=None,
    )

    assert "Planning strategy to follow:" in prompt
    assert "Match IDs from the feature exactly." in prompt
    assert "Project knowledge:" in prompt
    assert "Relevant local code examples:" in prompt


def test_node_prompt_warns_against_local_api_simulation():
    rules = UnifiedStepsAgent.LANGUAGE_RULES["typescript"]

    assert "local arrays" in rules
    assert "hardcoded dummy bearer tokens" in rules


def test_unified_steps_agent_requires_tool_grounding_for_node_api_scenario():
    agent = _agent()
    agent.capabilities = SimpleNamespace(supports_tools=True)
    api_plan = SimpleNamespace(
        snapshot_path="/tmp/repo",
        target_file="/tmp/repo/features/steps.ts",
        feature_content='Given an authenticated GET request to "/api/v1/Scenes"',
        scenario_name="Get scenes",
        steps_to_implement=[],
    )
    plain_plan = SimpleNamespace(
        snapshot_path="/tmp/repo",
        target_file="/tmp/repo/features/steps.ts",
        feature_content="Given I have a basket",
        scenario_name="Basket",
        steps_to_implement=[],
    )

    assert agent._should_require_repo_tool_grounding(api_plan, "typescript") is True
    assert agent._should_require_repo_tool_grounding(plain_plan, "typescript") is False


def test_validate_generated_code_rejects_local_api_fake_when_system_code_available():
    plan = SimpleNamespace(
        system_code_summary="export class ApiApp { get httpServer() {} }",
        feature_content="""
Feature: Scenes
  Scenario: Get all Scenes
    Given an authenticated GET request to "/api/v1/Scenes"
    Then the response status code should be 200
""",
        scenario_name="Get all Scenes",
        steps_to_implement=[
            'Given an authenticated GET request to "/api/v1/Scenes"',
            "Then the response status code should be 200",
        ],
    )
    code = """
import { Given, Then } from '@cucumber/cucumber';

Given('an authenticated GET request to {string}', async function () {
  this.__localInsertedScenes = [{ id: 'scene-1' }];
  this.response = { status: 200, body: this.__localInsertedScenes };
  this.authToken = 'test-token';
});

Then('the response status code should be {int}', function (status: number) {
  if (this.response.status !== status) throw new Error('wrong status');
});
""".strip()

    try:
        _agent()._validate_generated_code(code, "typescript", plan)
    except ValueError as exc:
        assert "simulação local" in str(exc)
    else:
        raise AssertionError("expected local API fake to be rejected")


def test_validate_generated_code_rejects_java_class_name_mismatch():
    plan = SimpleNamespace(
        target_file="/tmp/code/src/test/java/org/example/BiddingFeature.java",
        steps_to_implement=["Given bidding is enabled"],
    )
    code = """
package org.example;

import io.cucumber.java.en.Given;

public class WrongFeature {
    @Given("bidding is enabled")
    public void biddingIsEnabled() {
    }
}
""".strip()

    try:
        _agent()._validate_generated_code(code, "java", plan)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "BiddingFeature" in str(exc)
        assert "WrongFeature" in str(exc)


def test_validate_generated_code_rejects_missing_java_package():
    plan = SimpleNamespace(
        target_file="/tmp/code/src/test/java/org/example/BiddingFeature.java",
        steps_to_implement=["Given bidding is enabled"],
    )
    code = """
import io.cucumber.java.en.Given;

public class BiddingFeature {
    @Given("bidding is enabled")
    public void biddingIsEnabled() {
    }
}
""".strip()

    try:
        _agent()._validate_generated_code(code, "java", plan)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "package org.example;" in str(exc)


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


def test_ensure_generation_rejects_extra_step_definitions_outside_scope():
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
        assert "fora do escopo" in str(e)
        assert "4 step(s) detectados" in str(e)
        assert "3/3 cobertos" in str(e)


def _prompt_plan(**over):
    base = dict(
        scenario_name="S",
        steps_to_implement=["When I click"],
        feature_content="Feature: UI\n  Scenario: S\n    When I click\n    Then I see x",
        deps_context="",
        lang_context="",
        memory_context="",
        strategy="",
        warnings=[],
        project_knowledge=None,
        codebase_context="",
        target_file="features/step_definitions/s.rb",
        system_code_summary="",
        steps_present_in_target_file=[],
        snapshot_path="",
        raw_snapshot={},
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_build_user_prompt_omits_http_lib_for_ui_feature():
    prompt = _agent()._build_user_prompt(_prompt_plan(), "ruby", "net/http", "rspec", None)
    assert "Preferred HTTP library" not in prompt
    assert "Preferred assertion library: rspec" in prompt


def test_build_user_prompt_includes_http_lib_for_api_feature():
    plan = _prompt_plan(
        feature_content=(
            "Feature: API\n  Scenario: S\n"
            "    When I send a request\n    Then the response status code should be 200"
        ),
        steps_to_implement=["When I send a request"],
    )
    prompt = _agent()._build_user_prompt(plan, "ruby", "faraday", "rspec", None)
    assert "Preferred HTTP library: faraday" in prompt


def test_build_user_prompt_reframes_cross_language_system_code_and_drops_js_symbols():
    plan = _prompt_plan(
        system_code_summary="```javascript\nexport const addTodo = () => {}\n```",
        raw_snapshot={
            "system_code_files": [
                {"path": "src/store.js", "content": "export const addTodo = () => {}"}
            ]
        },
    )
    prompt = _agent()._build_user_prompt(plan, "ruby", "net/http", "rspec", None)
    # SUT em JS sob teste Ruby → header de REFERÊNCIA, não "USE these exact APIs".
    assert "System under test" in prompt
    # Símbolos JS não podem ser listados como "chamáveis" do Ruby.
    assert "Required identifiers to call" not in prompt


def test_build_user_prompt_wires_lint_profile_line_length(tmp_path):
    # Regressão do lint_profile órfão: limite de LineLength e regra de heredoc no prompt.
    (tmp_path / ".rubocop.yml").write_text("Layout/LineLength:\n  Max: 80\n", encoding="utf-8")
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    plan = _prompt_plan(snapshot_path=str(tmp_path))
    prompt = _agent()._build_user_prompt(plan, "ruby", "net/http", "rspec", None)
    assert "Layout/LineLength" in prompt
    assert "<= 80" in prompt
    assert "step block <= 25" in prompt
    assert "heredoc" in prompt.lower()
    assert "<<~JS" in prompt
    assert "rescue StandardError" in prompt

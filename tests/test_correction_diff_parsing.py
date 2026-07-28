from dataclasses import dataclass

import pytest

from src.agents.correction_agent import CorrectionAgent
from src.core.diff_system import CodeDiff, DiffOperation
from src.core.error_analysis import ErrorAnalysis


def _agent() -> CorrectionAgent:
    # _parse_diffs_from_response não depende do estado inicializado do agente
    return CorrectionAgent.__new__(CorrectionAgent)


class _FakeGraph:
    """Grafo create_agent falso: delega ao _SeqLLM e devolve {"messages": [AIMessage]}."""
    def __init__(self, llm):
        self.llm = llm

    def invoke(self, payload, config=None):
        from langchain_core.messages import AIMessage
        resp = self.llm.invoke(payload["messages"])
        return {"messages": [AIMessage(content=resp.content)]}


def _agent_with_llm(llm) -> CorrectionAgent:
    # A correção agora passa por um grafo create_agent (ReAct). Injetamos um grafo
    # FALSO; a lógica testada (parse, retry compacto, retry de handshake) é a mesma.
    agent = CorrectionAgent.__new__(CorrectionAgent)
    agent.llm = llm
    agent.thread_id = "test"
    agent.tool_timeout_seconds = 15
    agent._tool_events = []
    agent._prompt_artifacts = []
    agent._agent = _FakeGraph(llm)
    agent._ensure_agent = lambda system_prompt: None
    return agent


def test_correction_system_prompt_is_language_specific():
    ts_prompt = CorrectionAgent._build_system_prompt("typescript")
    ruby_prompt = CorrectionAgent._build_system_prompt("ruby")

    assert "Cucumber.js / TypeScript" in ts_prompt
    assert "hardcoded dummy bearer tokens" in ts_prompt
    assert "RuboCop" not in ts_prompt
    assert "Capybara" not in ts_prompt

    assert "Cucumber / Ruby" in ruby_prompt
    assert "RuboCop" in ruby_prompt
    assert "Capybara" in ruby_prompt
    assert "hardcoded dummy bearer tokens" not in ruby_prompt
    assert "local arrays" not in ruby_prompt


def test_correction_patch_prompts_keep_language_guardrails_isolated():
    ruby_diff = CorrectionAgent._build_diff_system_prompt("ruby")
    ts_search_replace = CorrectionAgent._build_search_replace_system_prompt("typescript")

    assert "RuboCop" in ruby_diff
    assert "fake routers/apps" not in ruby_diff

    assert "Cucumber.js / TypeScript" in ts_search_replace
    assert "fake routers/apps" in ts_search_replace
    assert "RuboCop" not in ts_search_replace


def test_timeout_guidance_keeps_js_api_warning_language_specific():
    analysis = ErrorAnalysis("[TIMEOUT 1200s] command exceeded limit")

    ts_guidance = CorrectionAgent._build_category_guidance(analysis, "typescript")
    ruby_guidance = CorrectionAgent._build_category_guidance(analysis, "ruby")

    assert "fake bearer tokens" in ts_guidance
    assert "fake bearer tokens" not in ruby_guidance


def test_selenium_stale_guidance_avoids_cached_item_native_and_hooks():
    guidance = CorrectionAgent._build_category_guidance(
        ErrorAnalysis("stale element reference: element is not attached"),
        "ruby",
    )

    assert "li.editing input.edit" in guidance
    assert "document.querySelector" in guidance
    assert "do not pass a cached `native` element" in guidance
    assert "Do not add Before/After hooks" in guidance


def test_storage_unavailable_guidance_points_to_before_after_hooks():
    guidance = CorrectionAgent._build_category_guidance(
        ErrorAnalysis(
            "Failed to read the 'localStorage' property from 'Window': "
            "Storage is disabled inside 'data:' URLs."
        ),
        "ruby",
    )

    assert "Before/After hooks" in guidance
    assert "after `visit(...)`" in guidance
    assert "Capybara.reset_sessions!" in guidance


def test_selenium_invalid_argument_guidance_targets_first_navigation_step():
    guidance = CorrectionAgent._build_category_guidance(
        ErrorAnalysis(
            'Given I am on "TodoMVC" page\n'
            "  invalid argument\n"
            "(Selenium::WebDriver::Error::InvalidArgumentError)"
        ),
        "ruby",
    )

    assert "FIRST failed browser/navigation step" in guidance
    assert "TodoMVC" in guidance
    assert "real app URL/path" in guidance


def test_capybara_ambiguous_guidance_narrows_main_scope():
    guidance = CorrectionAgent._build_category_guidance(
        ErrorAnalysis(
            'Ambiguous match, found 2 elements matching visible field "user_password" '
            "(Capybara::Ambiguous)"
        ),
        "ruby",
    )

    assert "FIRST failed step" in guidance
    assert "Do not scope form interactions to `body`" in guidance
    assert "match: :prefer_exact" in guidance


def test_completeness_error_reports_overlapping_page_step_patterns():
    plan = _MockPlan(
        language="ruby",
        file_extension=".rb",
        steps_to_implement=[
            "Then I should be on the password reset page",
            "Then I should be on the <page>",
        ],
    )
    code = """
Then(/^I should be on the password reset page$/) do
end

Then(/^I should be on the (.+)$/) do |page_name|
end
""".strip()

    with pytest.raises(ValueError) as exc:
        _agent()._validate_step_definition_completeness(plan, code)

    message = str(exc.value)
    assert "password reset page" in message
    assert "I should be on the (.+)" in message
    assert "(?!password reset page)" in message


def test_step_definition_ambiguous_guidance_narrows_page_regex():
    guidance = CorrectionAgent._build_category_guidance(
        ErrorAnalysis(
            "step definitions ambíguas detectadas: "
            "'Then I should be on the password reset page' matches multiple patterns"
        ),
        "ruby",
    )

    assert "Cucumber step-definition ambiguity" in guidance
    assert "negative lookahead" in guidance
    assert "(?!password reset page)" in guidance


def test_ruby_uninitialized_constant_guidance_avoids_db_namespace():
    guidance = CorrectionAgent._build_category_guidance(
        ErrorAnalysis("uninitialized constant Db (NameError)"),
        "ruby",
    )

    assert "uninitialized constant" in guidance
    assert "Db::" in guidance
    assert "Organisation.find_or_initialize_by" in guidance


def test_capybara_element_not_found_guidance_avoids_invented_main_content():
    guidance = CorrectionAgent._build_category_guidance(
        ErrorAnalysis('Unable to find css "#main-content" (Capybara::ElementNotFound)'),
        "ruby",
    )

    assert "missing-element" in guidance
    assert "#main-content" in guidance
    assert "section#main" in guidance


def test_diff_scope_rejects_downstream_step_when_first_step_failed():
    code = """
Given('I am on {string} page') do |page_name|
  visit page_name
end

Then('I should see {string} in the list') do |text|
  within 'ul.todo-list > li' do
    expect(page).to have_selector('label', text: text)
  end
end
""".strip()
    fault = {
        "first_failed_step": 'Given I am on "TodoMVC" page',
        "failing_steps": ['Given I am on "TodoMVC" page'],
        "error_patterns": ["I am on {string} page"],
    }
    bad_diff = CodeDiff(
        operation=DiffOperation.REPLACE,
        old_code=(
            "Then('I should see {string} in the list') do |text|\n"
            "  within 'ul.todo-list > li' do\n"
            "    expect(page).to have_selector('label', text: text)\n"
            "  end\n"
            "end"
        ),
        new_code=(
            "Then('I should see {string} in the list') do |text|\n"
            "  expect(page).to have_selector('ul.todo-list li label', text: text)\n"
            "end"
        ),
        reason="wrongly patch downstream assertion",
    )

    with pytest.raises(ValueError, match="fora do primeiro item falho"):
        _agent()._validate_diffs_against_fault_scope(code, "ruby", [bad_diff], fault)


def test_diff_scope_allows_first_failed_step_patch():
    code = """
Given('I am on {string} page') do |page_name|
  visit page_name
end

Then('I should see {string} in the list') do |text|
  expect(page).to have_selector('label', text: text)
end
""".strip()
    fault = {
        "first_failed_step": 'Given I am on "TodoMVC" page',
        "failing_steps": ['Given I am on "TodoMVC" page'],
        "error_patterns": ["I am on {string} page"],
    }
    good_diff = CodeDiff(
        operation=DiffOperation.REPLACE,
        old_code=(
            "Given('I am on {string} page') do |page_name|\n"
            "  visit page_name\n"
            "end"
        ),
        new_code=(
            "Given('I am on {string} page') do |_page_name|\n"
            "  visit '/'\n"
            "end"
        ),
        reason="fix invalid navigation path",
    )

    _agent()._validate_diffs_against_fault_scope(code, "ruby", [good_diff], fault)


def test_diff_scope_rejects_downstream_typescript_step_when_first_step_failed():
    code = """
Given('an authenticated GET request to {string}', async function (route: string) {
  this.response = await request(this.httpServer).get(route);
});

Then('the response status code should be {int}', function (status: number) {
  expect(this.response.status).to.equal(status);
});
""".strip()
    fault = {
        "first_failed_step": 'Given an authenticated GET request to "/api/v1/Scenes"',
        "failing_steps": ['Given an authenticated GET request to "/api/v1/Scenes"'],
        "error_patterns": ["an authenticated GET request to {string}"],
    }
    bad_diff = CodeDiff(
        operation=DiffOperation.REPLACE,
        old_code=(
            "Then('the response status code should be {int}', function (status: number) {\n"
            "  expect(this.response.status).to.equal(status);\n"
            "});"
        ),
        new_code=(
            "Then('the response status code should be {int}', function (status: number) {\n"
            "  expect(this.response?.status ?? 200).to.equal(status);\n"
            "});"
        ),
        reason="wrongly patch downstream assertion",
    )

    with pytest.raises(ValueError, match="fora do primeiro item falho"):
        _agent()._validate_diffs_against_fault_scope(code, "typescript", [bad_diff], fault)


def test_parse_diffs_from_valid_json_array():
    raw = """
    [
      {
        "operation": "delete",
        "old_code": "require 'uri'",
        "new_code": null,
        "reason": "Remove duplicate require",
        "context_before": "require 'json'",
        "context_after": "require 'net/http'"
      }
    ]
    """

    diffs = _agent()._parse_diffs_from_response(raw)
    assert len(diffs) == 1
    assert diffs[0].operation == DiffOperation.DELETE
    assert diffs[0].old_code == "require 'uri'"


def test_parse_diffs_recovers_when_json_array_is_truncated():
    raw = """
    [
      {
        "operation": "delete",
        "old_code": "require 'uri'",
        "new_code": null,
        "reason": "Remove duplicate require",
        "context_before": "require 'json'",
        "context_after": "require 'net/http'"
      },
      {
    """

    diffs = _agent()._parse_diffs_from_response(raw)
    assert len(diffs) == 1
    assert diffs[0].operation == DiffOperation.DELETE
    assert diffs[0].old_code == "require 'uri'"


def test_parse_diffs_raises_when_no_valid_diff_can_be_recovered():
    raw = """
    [
      {
    """

    with pytest.raises(ValueError, match="Nenhum diff válido|Resposta não é JSON válido"):
        _agent()._parse_diffs_from_response(raw)


@dataclass
class _MockPlan:
    repository: str = "repo"
    scenario_name: str = "scenario"
    language: str = "nodejs"
    file_extension: str = ".ts"
    target_file: str = "/tmp/features/step_definitions/login_steps.ts"
    steps_to_implement: list = None
    lang_context: str = "## Linguagem\nnodejs"
    deps_context: str = "## Dependências\n@cucumber/cucumber, supertest, chai"

    def __post_init__(self):
        if self.steps_to_implement is None:
            self.steps_to_implement = ["Given x", "When y", "Then z"]


class _MockHistory:
    attempt_count = 1

    @staticmethod
    def format_deduplicated_summary(max_chars: int = 1000) -> str:
        return "No repeated failures."


class _Resp:
    def __init__(self, content: str):
        self.content = content


class _SeqLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.messages = []

    def invoke(self, messages):
        self.calls += 1
        self.messages.append(messages)
        idx = min(self.calls - 1, len(self.responses) - 1)
        return _Resp(self.responses[idx])


class _NoJsonCaps:
    supports_json_mode = False


def test_analyze_and_diff_retries_with_compact_prompt_after_truncated_json():
    first_truncated = """```json
[
  {
    "operation": "replace",
    "old_code": "// pending step",
    "new_code": "Given('a
"""
    second_valid = """
[
  {
    "operation": "replace",
    "old_code": "// pending step",
    "new_code": "Given('a user is authenticated', function () { return true; });",
    "reason": "Implement pending step"
  }
]
"""
    llm = _SeqLLM([first_truncated, second_valid])
    agent = _agent_with_llm(llm)

    diffs = agent.analyze_and_diff(
        plan=_MockPlan(),
        current_code="// pending step",
        error_log="pending step not implemented",
        error_history=_MockHistory(),
        rag_context=None,
    )

    assert llm.calls == 2
    assert len(diffs) == 1
    assert diffs[0].operation == DiffOperation.REPLACE
    assert diffs[0].old_code == "// pending step"


def test_analyze_and_diff_without_json_mode_fails_fast_and_skips_retry():
    first_truncated = """```json
[
  {
    "operation": "replace",
    "old_code": "// pending step",
    "new_code": "Given('a
"""
    llm = _SeqLLM([first_truncated, "[]"])
    llm._brin_capabilities = _NoJsonCaps()
    agent = _agent_with_llm(llm)

    with pytest.raises(ValueError, match="fallback para outra estratégia"):
        agent.analyze_and_diff(
            plan=_MockPlan(),
            current_code="// pending step",
            error_log="pending step not implemented",
            error_history=_MockHistory(),
            rag_context=None,
        )

    assert llm.calls == 1


def test_parse_search_replace_blocks():
    raw = """
<<<<<<< SEARCH
const baseUrl = process.env.BASE_URL || 'http://localhost:3000';
=======
const baseUrl = process.env.BASE_URL || 'http://localhost:4000';
>>>>>>> REPLACE
"""
    edits = _agent()._parse_search_replace_from_response(raw)
    assert len(edits) == 1
    assert "localhost:3000" in edits[0].search
    assert "localhost:4000" in edits[0].replace


class _MockCaps:
    supports_tools = True
    supports_json_mode = True
    supports_prefill_assistant = False


def test_build_target_file_context_requires_java_class_name():
    plan = _MockPlan(language="java", file_extension=".java", target_file="/tmp/src/test/java/org/example/BiddingFeature.java")

    context = _agent()._build_target_file_context(plan, "java")

    assert "Target file: /tmp/src/test/java/org/example/BiddingFeature.java" in context
    assert "Required public class name: BiddingFeature" in context
    assert "Required package declaration: package org.example;" in context


def test_analyze_and_diff_retries_when_model_requests_context():
    # Antes testava o clear de SimpleMemory entre retries. SimpleMemory foi removido
    # (memória agora é o checkpointer do create_agent). Mantemos a parte ainda válida:
    # quando o modelo pede contexto na 1ª resposta, há retry compacto e saem diffs.
    llm = _SeqLLM(
        [
            "Please paste the broken TypeScript step-definition file and the error log.",
            """
[
  {
    "operation": "replace",
    "old_code": "// pending step",
    "new_code": "Given('a user is authenticated', function () { return true; });",
    "reason": "Implement pending step"
  }
]
""",
        ]
    )
    llm._brin_capabilities = _MockCaps()
    agent = _agent_with_llm(llm)

    diffs = agent.analyze_and_diff(
        plan=_MockPlan(),
        current_code="// pending step",
        error_log="pending step not implemented",
        error_history=_MockHistory(),
        rag_context=None,
    )

    assert len(diffs) == 1
    assert llm.calls == 2

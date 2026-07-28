from types import SimpleNamespace

from src.agents.planning_agent import ExecutionPlan
from src.core.error_analysis import AttemptRecord, ErrorAnalysis
from src.core.language_router import LanguageRouter
from src.core.pipeline import Pipeline
from src.core.project_analyzer import ProjectKnowledge
from src.core.project_info import ProjectInfo
from src.core.step_coverage import compute_step_coverage


class _FailPlanner:
    def plan(self, _snapshot):
        raise ValueError("planning boom")


def _result_seed():
    return {
        "repository": "repo",
        "language": "nodejs",
        "snapshot_path": "/tmp/snapshot",
        "scenario_name": "scenario",
        "success": False,
        "attempts": 0,
        "attempts_log": [],
        "final_code": None,
        "cucumber_metrics": None,
        "effectiveness": None,
        "run_id": None,
        "model_name": None,
        "provider": None,
        "rag_enabled": False,
        "rag_mode": "rag_off",
        "correction_mode": "baseline_json_diff",
        "all_steps_passed": False,
        "has_undefined_steps": False,
        "has_failed_steps": False,
        "scenarios_passed": 0,
        "scenarios_total": 0,
        "steps_passed": 0,
        "steps_total": 0,
        "started_at": "now",
        "finished_at": None,
        "error": None,
        "planning_agent_tools": None,
    }


def _pipeline(planner=None):
    return Pipeline(
        planning_agent=planner or SimpleNamespace(plan=lambda snapshot: snapshot),
        generation_agent=SimpleNamespace(),
        correction_agent=SimpleNamespace(),
        llm=SimpleNamespace(),
        use_rag=False,
    )


def _plan(snapshot_path="/tmp/snapshot"):
    return ExecutionPlan(
        repository="repo",
        language="nodejs",
        snapshot_path=snapshot_path,
        target_file=f"{snapshot_path}/features/steps/demo.steps.ts",
        file_extension=".ts",
        feature_content="Feature: Demo\n  Scenario: scenario\n    Given a valid request",
        scenario_name="scenario",
        project_info=ProjectInfo("nodejs", snapshot_path),
        steps_to_implement=["Given a valid request"],
        lang_context="Node.js TypeScript",
        deps_context="axios, chai",
        system_code_summary="_Nenhum arquivo de sistema_",
        build_file_summary="package.json",
        strategy="Implement the request step.",
        warnings=[],
        docker_commands=["npm test"],
        project_knowledge=ProjectKnowledge(
            repository="repo",
            language="nodejs",
            http_client="axios",
            assertion_library="chai",
        ),
    )


def test_pipeline_exposes_langgraph_workflow_summary():
    pipeline = _pipeline()

    summary = pipeline.get_workflow_runtime_summary()

    assert summary["backend"] == "langgraph"
    assert summary["graph_class"] == "CompiledStateGraph"
    assert summary["state_schema"] == "PipelineState"
    assert summary["nodes"] == ["plan", "attempt", "execute", "finish"]
    assert summary["checkpointer_enabled"] is True
    assert summary["store_backend"] == "InMemoryStore"
    assert summary["thread_id"] is None


def test_pipeline_plan_node_routes_to_finish_on_planning_failure():
    pipeline = _pipeline(planner=_FailPlanner())
    snapshot = {
        "repository": "repo",
        "language": "nodejs",
        "snapshot_path": "/tmp/snapshot",
        "scenario_name": "scenario",
    }

    command = pipeline._graph_plan_node(
        pipeline._build_initial_state(snapshot, _result_seed(), "thread-1"),
        SimpleNamespace(store=pipeline.workflow_store),
    )

    assert command.goto == "finish"
    assert "PlanningAgent falhou" in command.update["result"]["error"]
    assert command.update["status"] == "planning_failed"


def test_pipeline_plan_node_loads_repo_memory_into_plan():
    pipeline = _pipeline(planner=SimpleNamespace(plan=lambda snapshot: _plan(snapshot["snapshot_path"])))
    snapshot = {
        "repository": "repo",
        "language": "nodejs",
        "snapshot_path": "/tmp/snapshot",
        "scenario_name": "scenario",
    }
    pipeline._remember_repo_failure(
        pipeline.workflow_store,
        repo="repo",
        lang="nodejs",
        scenario_name="older scenario",
        record=AttemptRecord(
            attempt=1,
            phase="correction",
            code="const noop = true;",
            error_log="Cannot find module 'left-pad'",
            analysis=ErrorAnalysis("Cannot find module 'left-pad'"),
        ),
    )

    command = pipeline._graph_plan_node(
        pipeline._build_initial_state(snapshot, _result_seed(), "thread-2"),
        SimpleNamespace(store=pipeline.workflow_store),
    )

    assert command.goto == "attempt"
    assert command.update["repo_history_payload"]
    assert "left-pad" in command.update["plan_payload"]["memory_context"]


def test_finalize_restores_best_attempt_from_attempt_log(tmp_path):
    pipeline = _pipeline()
    code_path = tmp_path / "attempt_02_correction.rb"
    code_path.write_text("Given('a') do\nend\n", encoding="utf-8")
    result = _result_seed()
    result["attempts"] = 4
    result["attempts_log"] = [
        {
            "attempt": 1,
            "returncode": 1,
            "passed": False,
            "failure_reason": "rubocop_lint",
            "cucumber_metrics": {"scenarios": {}, "steps": {}},
        },
        {
            "attempt": 2,
            "returncode": 1,
            "passed": False,
            "failure_reason": "unknown",
            "cucumber_metrics": {
                "scenarios": {"failed": 1, "total": 1},
                "steps": {"failed": 1, "skipped": 1, "passed": 6, "total": 8},
            },
            "replay": {"code_path": str(code_path)},
            "effectiveness": {"compilation": True},
        },
        {
            "attempt": 4,
            "returncode": 1,
            "passed": False,
            "failure_reason": "rubocop_lint",
            "cucumber_metrics": {"scenarios": {}, "steps": {}},
        },
    ]
    snapshot = {
        "repository": "repo",
        "language": "ruby",
        "snapshot_path": str(tmp_path),
        "scenario_name": "scenario",
    }
    state = pipeline._build_initial_state(snapshot, result, "thread-best")

    final = pipeline._finalize_result_from_state(state)

    assert final["reverted_to_best"] is True
    assert final["best_attempt"] == 2
    assert final["final_code"] == "Given('a') do\nend\n"
    assert final["steps_passed"] == 6
    assert final["steps_total"] == 8
    assert final["cucumber_metrics"]["steps"]["passed"] == 6


def test_finalize_prefers_earliest_attempt_when_best_metrics_tie(tmp_path):
    pipeline = _pipeline()
    attempt_02_code = "Given('a') do\n  :attempt_02\nend\n"
    attempt_03_code = "Given('a') do\n  :attempt_03\nend\n"
    code_path_02 = tmp_path / "attempt_02_correction.rb"
    code_path_03 = tmp_path / "attempt_03_correction.rb"
    code_path_02.write_text(attempt_02_code, encoding="utf-8")
    code_path_03.write_text(attempt_03_code, encoding="utf-8")
    tied_metrics = {
        "scenarios": {"failed": 1, "total": 1},
        "steps": {"failed": 1, "passed": 8, "total": 9},
    }
    result = _result_seed()
    result["attempts"] = 4
    result["attempts_log"] = [
        {
            "attempt": 2,
            "returncode": 1,
            "passed": False,
            "failure_reason": "unknown",
            "cucumber_metrics": tied_metrics,
            "replay": {"code_path": str(code_path_02)},
        },
        {
            "attempt": 3,
            "returncode": 1,
            "passed": False,
            "failure_reason": "unknown",
            "cucumber_metrics": tied_metrics,
            "replay": {"code_path": str(code_path_03)},
        },
        {
            "attempt": 4,
            "returncode": 1,
            "passed": False,
            "failure_reason": "unknown",
            "cucumber_metrics": {
                "scenarios": {"failed": 1, "total": 1},
                "steps": {"failed": 2, "passed": 7, "total": 9},
            },
        },
    ]
    snapshot = {
        "repository": "repo",
        "language": "ruby",
        "snapshot_path": str(tmp_path),
        "scenario_name": "scenario",
    }
    state = pipeline._build_initial_state(snapshot, result, "thread-best-tie")

    final = pipeline._finalize_result_from_state(state)

    assert final["reverted_to_best"] is True
    assert final["best_attempt"] == 2
    assert final["final_code"] == attempt_02_code
    assert final["steps_passed"] == 8
    assert final["steps_total"] == 9


def test_self_eval_filters_false_missing_steps_when_coverage_matches():
    code = """
import { Given, Then } from '@cucumber/cucumber';

Given('an authenticated GET request to {string}', async function (path: string) {
  this.response = await request(this.baseUrl).get(path);
});

Then('the response status code should be {int}', function (statusCode: number) {
  expect(this.response.status).to.equal(statusCode);
});

Then('the response body will be an array containing', function (docString: string) {
  expect(this.response.body).to.deep.include(JSON.parse(docString));
});
""".strip()
    expected_steps = [
        'Given an authenticated GET request to "/api/v1/Books"',
        'Given an authenticated GET request to "/api/v1/Books?include=author"',
        "Then the response status code should be 200",
        "Then the response body will be an array containing [DocString]",
    ]
    coverage = compute_step_coverage(expected_steps, code, "typescript")

    filtered = Pipeline._filter_self_eval_issues_after_coverage(
        [
            'Missing step definitions for: Given an authenticated GET request to "/api/v1/Books"',
            "Missing step definition for: Then the response status code should be 200",
            "Response body assertion does not parse the DocString JSON",
        ],
        coverage,
    )

    assert coverage["covered_steps"] == coverage["expected_steps"]
    assert filtered == ["Response body assertion does not parse the DocString JSON"]


def test_self_eval_filters_fragment_truncation_false_positive_when_coverage_matches():
    code = """
import { Given, Then } from '@cucumber/cucumber';

Given('an authenticated GET request to {string}', async function (path: string) {
  this.response = await request(this.baseUrl).get(path);
});

Then('the response status code should be {int}', function (statusCode: number) {
  expect(this.response.status).to.equal(statusCode);
});
""".strip()
    coverage = compute_step_coverage(
        [
            'Given an authenticated GET request to "/api/v1/Books"',
            "Then the response status code should be 200",
        ],
        code,
        "typescript",
    )

    filtered = Pipeline._filter_self_eval_issues_after_coverage(
        [
            "No step definitions are present in the provided code fragment.",
            "File is truncated (ends mid-catch) so even if steps exist later they are not visible in this fragment.",
        ],
        coverage,
    )

    assert coverage["covered_steps"] == coverage["expected_steps"]
    assert filtered == []


def test_self_eval_filters_excerpt_ellipsis_false_positive_when_coverage_matches():
    code = """
When('I double click on the item') do
  label = find('label')
  label.double_click
end
""".strip()
    coverage = compute_step_coverage(
        ["When I double click on the item"],
        code,
        "ruby",
    )

    filtered = Pipeline._filter_self_eval_issues_after_coverage(
        [
            "The body of the When('I double click on the item') step is truncated in the excerpt (ellipsis present).",
        ],
        coverage,
    )

    assert coverage["covered_steps"] == coverage["expected_steps"]
    assert filtered == []


def test_self_eval_code_excerpt_focuses_on_step_definitions_after_helpers():
    helper_lines = "\n".join(f"function helper{i}() {{ return {i}; }}" for i in range(80))
    code = f"""
import {{ Given, Then }} from '@cucumber/cucumber';

{helper_lines}

Given('an authenticated GET request to {{string}}', async function (path: string) {{
  this.response = await request(this.baseUrl).get(path);
}});

Then('the response status code should be {{int}}', function (statusCode: number) {{
  expect(this.response.status).to.equal(statusCode);
}});
""".strip()

    excerpt = Pipeline._build_self_eval_code_excerpt(code, "typescript", max_chars=3000)

    assert "Given('an authenticated GET request to {string}'" in excerpt
    assert "Then('the response status code should be {int}'" in excerpt
    assert "function helper79" not in excerpt


def test_self_eval_code_excerpt_keeps_long_ruby_step_body_complete():
    long_body = "\n".join(f"  step_line_{idx} = {idx}" for idx in range(28))
    code = f"""
def helper_before
end

When('I double click on the item') do
{long_body}
end

Then('the item should be editable') do
  expect(page).to have_css('.editing')
end
""".strip()

    excerpt = Pipeline._build_self_eval_code_excerpt(code, "ruby", max_chars=6000)

    assert "When('I double click on the item') do" in excerpt
    assert "  step_line_27 = 27" in excerpt
    assert "Then('the item should be editable') do" in excerpt
    assert "..." not in excerpt


def test_fault_localization_focuses_first_failed_cucumber_step_not_skipped_steps():
    pipeline = _pipeline()
    code = """
Given('I am working on first item in the list') do
  @first_item = first('ul.todo-list > li')
end

When('I double click on the item') do
  @first_item.find('label').double_click
end

When('I clear the edit form for the item') do
  edit = find('ul.todo-list > li.editing').find('input.edit', visible: :all)
  edit.set('')
end

When('I enter {string} in the edit form for the item') do |value|
  find('input.edit').set(value)
end

When('I click on the page footer') do
  find('.footer').click
end
""".strip()
    log = """
tests_1 |     Given I am working on first item in the list                  # features/step_definitions/steps.rb:1
tests_1 |     When I double click on the item                               # features/step_definitions/steps.rb:5
tests_1 |     And I clear the edit form for the item                        # features/step_definitions/steps.rb:9
tests_1 |       stale element reference: element is not attached to the page document
tests_1 |         (Selenium::WebDriver::Error::StaleElementReferenceError)
tests_1 |       ./features/step_definitions/steps.rb:10:in `"I clear the edit form for the item"'
tests_1 |     And I enter "Updated todo item" in the edit form for the item # features/step_definitions/steps.rb:14
tests_1 |     And I click on the page footer                                # features/step_definitions/steps.rb:18
tests_1 |     Then I should see "Updated todo item" in the list             # features/step_definitions/steps.rb:22
tests_1 | 8 steps (1 failed, 3 skipped, 4 passed)
""".strip()
    plan = SimpleNamespace(
        steps_to_implement=[
            "Given I am working on first item in the list",
            "When I double click on the item",
            "And I clear the edit form for the item",
            'And I enter "Updated todo item" in the edit form for the item',
            "And I click on the page footer",
            'Then I should see "Updated todo item" in the list',
        ]
    )

    fault = pipeline._localize_fault(code, log, "ruby", plan)

    assert fault["first_failed_step"] == "And I clear the edit form for the item"
    assert fault["failing_steps"] == ["And I clear the edit form for the item"]
    assert "edit.set('')" in fault["step_snippets"]["And I clear the edit form for the item"]
    assert "I enter {string}" not in "\n".join(fault["step_snippets"].values())


def test_fault_localization_maps_background_stack_pattern_to_concrete_failed_step():
    pipeline = _pipeline()
    code = """
Given('I am on {string} page') do |page_name|
  visit page_name
end

Given('there are {int} todo items') do |count|
  count.times { |idx| add_todo("Item #{idx}") }
end

Then('I should see {string} in the list') do |text|
  expect(page).to have_selector('ul.todo-list li label', text: text)
end
""".strip()
    log = """
tests_1 |   Background:                    # features/editing.feature:3
tests_1 |     Given I am on "TodoMVC" page # features/step_definitions/steps.rb:3
tests_1 |       invalid argument
tests_1 |         (Session info: headless chrome=96.0.4664.93) (Selenium::WebDriver::Error::InvalidArgumentError)
tests_1 |       ./features/step_definitions/steps.rb:4:in `"I am on {string} page"'
tests_1 |       features/editing.feature:4:in `Given I am on "TodoMVC" page'
tests_1 |     And there are 5 todo items   # features/step_definitions/steps.rb:7
tests_1 |
tests_1 |   Scenario: Removing focus from the form saves the item
tests_1 |     Then I should see "Updated todo item" in the list # features/step_definitions/steps.rb:11
tests_1 | 8 steps (1 failed, 7 skipped)
""".strip()
    plan = SimpleNamespace(
        steps_to_implement=[
            'Given I am on "TodoMVC" page',
            "And there are 5 todo items",
            'Then I should see "Updated todo item" in the list',
        ]
    )

    fault = pipeline._localize_fault(code, log, "ruby", plan)

    assert fault["first_failed_step"] == 'Given I am on "TodoMVC" page'
    assert fault["failing_steps"] == ['Given I am on "TodoMVC" page']
    assert "visit page_name" in fault["step_snippets"]['Given I am on "TodoMVC" page']
    assert "I should see {string}" not in "\n".join(fault["step_snippets"].values())


def test_fault_localization_extracts_typescript_cucumber_expression_snippet():
    pipeline = _pipeline()
    code = """
Given('an authenticated GET request to {string}', async function (route: string) {
  this.response = await request(this.httpServer).get(route);
});

Then('the response status code should be {int}', function (status: number) {
  expect(this.response.status).to.equal(status);
});
""".strip()
    log = """
tests_1 |     Given an authenticated GET request to "/api/v1/Scenes" # features/steps.ts:1
tests_1 |       Error: connect ECONNREFUSED 127.0.0.1:3000
tests_1 |     Then the response status code should be 200 # features/steps.ts:5
tests_1 | 2 steps (1 failed, 1 skipped)
""".strip()
    plan = SimpleNamespace(
        steps_to_implement=[
            'Given an authenticated GET request to "/api/v1/Scenes"',
            "Then the response status code should be 200",
        ]
    )

    fault = pipeline._localize_fault(code, log, "typescript", plan)

    assert fault["first_failed_step"] == 'Given an authenticated GET request to "/api/v1/Scenes"'
    assert "request(this.httpServer).get(route)" in fault["step_snippets"][
        'Given an authenticated GET request to "/api/v1/Scenes"'
    ]
    assert "response status code" not in "\n".join(fault["step_snippets"].values())


def test_fault_localization_focuses_failed_before_hook_not_first_skipped_step():
    pipeline = _pipeline()
    code = """
Before do
  reset_todo_app
end

Given('I am working on first item in the list') do
  @first_item = first('ul.todo-list > li')
end
""".strip()
    log = """
tests_1 |     Before # features/step_definitions/steps.rb:1
tests_1 |       undefined method `reset_todo_app' for #<Object:0x0000> (NoMethodError)
tests_1 |       ./features/step_definitions/steps.rb:2:in `block in <top (required)>'
tests_1 |     Given I am working on first item in the list # features/step_definitions/steps.rb:5
tests_1 | 1 scenario (1 failed)
tests_1 | 1 step (1 skipped)
""".strip()
    plan = SimpleNamespace(
        steps_to_implement=[
            "Given I am working on first item in the list",
        ]
    )

    fault = pipeline._localize_fault(code, log, "ruby", plan)

    assert fault["first_failed_step"] == "Before hook"
    assert fault["failing_hooks"] == ["Before hook"]
    assert fault["failing_steps"] == []
    assert "reset_todo_app" in fault["hook_snippets"]["Before hook"]
    assert fault["step_snippets"] == {}


def test_pipeline_plan_roundtrip_keeps_memory_context():
    pipeline = _pipeline()
    plan = _plan()
    plan.memory_context = "Known repo memory"

    restored = pipeline._deserialize_plan(pipeline._serialize_plan(plan))

    assert restored.memory_context == "Known repo memory"
    assert restored.project_knowledge is not None
    assert restored.project_knowledge.http_client == "axios"


def test_language_router_propagates_timeout_to_unified_agent(tmp_path):
    agent = LanguageRouter().route(
        _plan(str(tmp_path)),
        SimpleNamespace(),
        timeout_seconds=123,
    )

    assert agent.timeout_seconds == 123


def test_pipeline_specialized_generation_passes_llm_timeout_to_router(tmp_path):
    pipeline = _pipeline()
    pipeline.llm_timeout = 123
    plan = _plan(str(tmp_path))
    captured = {}

    class RoutedGenerationAgent:
        def set_thread_id(self, thread_id):
            captured["thread_id"] = thread_id

        def generate(self, _plan, rag_context=None):
            captured["rag_context"] = rag_context
            return "Given('a valid request') do\nend\n"

    def route(plan_arg, llm_arg, *, timeout_seconds=None):
        captured["plan"] = plan_arg
        captured["llm"] = llm_arg
        captured["timeout_seconds"] = timeout_seconds
        return RoutedGenerationAgent()

    pipeline.language_router = SimpleNamespace(route=route)
    snapshot = {
        "repository": "repo",
        "language": "nodejs",
        "snapshot_path": str(tmp_path),
        "scenario_name": "scenario",
    }
    state = pipeline._build_initial_state(snapshot, _result_seed(), "thread-generation")
    state.update(
        {
            "plan_payload": pipeline._serialize_plan(plan),
            "feature_domain": "api",
            "local_history_payload": [],
            "repo_history_payload": [],
        }
    )

    command = pipeline._graph_attempt_node(
        state,
        SimpleNamespace(store=pipeline.workflow_store),
    )

    assert command.goto == "execute"
    assert captured["timeout_seconds"] == 123
    assert captured["plan"].target_file == plan.target_file


def test_pipeline_merge_histories_deduplicates_equivalent_serialized_attempts():
    pipeline = _pipeline()
    original = AttemptRecord(
        attempt=2,
        phase="correction",
        code="Given('a valid request', async function () {});",
        error_log="SyntaxError: unexpected token",
        analysis=ErrorAnalysis("SyntaxError: unexpected token"),
        correction_strategy="json_diff",
        primary_blocker="syntax",
        timestamp="2026-06-13T19:11:15",
    )
    payload = pipeline._serialize_attempt_record(original)

    repo_history = pipeline._deserialize_error_history([payload])
    local_history = pipeline._deserialize_error_history([payload])
    merged = pipeline._merge_histories(repo_history, local_history)

    assert merged.attempt_count == 1
    assert len(merged.records) == 1


def test_pipeline_build_attempt_control_summarizes_history_and_resets():
    pipeline = _pipeline()
    plan = _plan()
    plan.memory_context = "Known repo memory summary"
    repo_history = pipeline._deserialize_error_history([
        pipeline._serialize_attempt_record(
            AttemptRecord(
                attempt=1,
                phase="validation",
                code="const base = true;",
                error_log="SyntaxError: boom",
                analysis=ErrorAnalysis("SyntaxError: boom"),
                correction_strategy="generation",
                primary_blocker="syntax",
                timestamp="2026-06-13T19:00:00",
            )
        )
    ])
    local_history = pipeline._deserialize_error_history([
        pipeline._serialize_attempt_record(
            AttemptRecord(
                attempt=2,
                phase="correction",
                code="const fixed = true;",
                error_log="Cannot find module 'x'",
                analysis=ErrorAnalysis("Cannot find module 'x'"),
                correction_strategy="json_diff",
                failure_reason="missing_module",
                primary_blocker="language",
                timestamp="2026-06-13T19:05:00",
            )
        )
    ])
    merged = pipeline._merge_histories(repo_history, local_history)

    control = pipeline._build_attempt_control(
        attempt=2,
        phase="correção",
        attempt_strategy="json_diff",
        plan=plan,
        previous_code="const base = true;",
        current_code="const fixed = true;",
        local_history=local_history,
        repo_history=repo_history,
        merged_history=merged,
        prompt_artifacts=[
            {
                "kind": "correction_json_diff",
                "role": "correction_json_diff",
                "response_chars": 123,
                "metadata": {"mode": "compact_retry"},
            }
        ],
        agent_tools=[
            {
                "role": "correction",
                "agent_name": "CorrectionAgent",
                "tool_runtime": {"total_calls": 3, "unique_tools": ["patch_scope_tool"]},
                "memory_summary": {"enabled": True, "backend": "simple_buffer"},
                "context_resets": {
                    "reset_count": 1,
                    "events": [{"reason": "stateless_correction_invoke"}],
                },
            }
        ],
        patch_ranking=[
            {
                "strategy": "json_diff",
                "total_score": 87.5,
                "similarity": 0.91,
                "changed_lines": 2,
                "gate_result": {
                    "primary_blocker": None,
                    "auto_fixes_applied": [],
                },
            }
        ],
        gate_result={
            "should_skip_docker": False,
            "primary_blocker": None,
            "code_changed": False,
            "auto_fixes_applied": [],
            "stages": [{"name": "syntax", "passed": True, "blocking": False, "errors": 0, "warnings": 0}],
        },
        execution_outcome={"status": "docker_passed", "passed": True},
    )

    assert control["selected_strategy"] == "json_diff"
    assert control["history_context"]["repo_attempts"] == 1
    assert control["history_context"]["local_attempts"] == 1
    assert control["prompt_context"]["count"] == 1
    assert control["agent_observability"][0]["context_reset_count"] == 1
    assert control["patch_selection"]["selected_strategy"] == "json_diff"
    assert control["pre_execution_gate"]["should_skip_docker"] is False


def test_pipeline_build_result_trace_exposes_prompt_and_response_per_stage():
    pipeline = _pipeline()
    result = _result_seed()
    result["planning_agent_tools"] = {
        "role": "planning",
        "agent_name": "PlanningAgent",
        "tool_runtime": {
            "total_calls": 1,
            "successful_calls": 1,
            "failed_calls": 0,
            "unique_tools": ["inspect_project"],
            "events": [
                {
                    "tool_name": "inspect_project",
                    "status": "success",
                    "payload_bytes": 10,
                    "response_bytes": 50,
                    "execution_mode": "native_agent",
                }
            ],
        },
    }
    result["planning_prompt_artifacts"] = [
        {
            "artifact_id": "plan-1",
            "timestamp": "2026-06-15T10:00:00",
            "role": "planning",
            "agent_name": "PlanningAgent",
            "kind": "planning",
            "system_prompt": "You are the planner",
            "user_prompt": "Read the feature",
            "prefill": "",
            "response_text": "{\"target_file\":\"demo.steps.ts\"}",
            "response_chars": 31,
            "metadata": {"mode": "json"},
            "response_metadata": {"finish_reason": "stop"},
        }
    ]
    result["planning_stage"] = {
        "agent_tools": result["planning_agent_tools"],
        "prompt_artifacts": result["planning_prompt_artifacts"],
    }
    result["attempts_log"] = [
        {
            "attempt": 1,
            "phase": "geração",
            "correction_strategy": "generation",
            "passed": True,
            "agent_tools": [
                {
                    "role": "generation",
                    "agent_name": "UnifiedStepsAgent",
                    "tool_runtime": {
                        "total_calls": 2,
                        "successful_calls": 2,
                        "failed_calls": 0,
                        "unique_tools": ["read_file", "search_repo"],
                        "events": [
                            {
                                "tool_name": "read_file",
                                "status": "success",
                                "payload_bytes": 12,
                                "response_bytes": 90,
                                "execution_mode": "native_agent",
                                "arguments": {"path": "features/demo.feature"},
                            },
                            {
                                "tool_name": "search_repo",
                                "status": "success",
                                "payload_bytes": 18,
                                "response_bytes": 120,
                                "execution_mode": "native_agent",
                            },
                        ],
                    },
                }
            ],
            "prompt_artifacts": [
                {
                    "artifact_id": "gen-1",
                    "timestamp": "2026-06-15T10:01:00",
                    "role": "generation",
                    "agent_name": "UnifiedStepsAgent",
                    "kind": "generation",
                    "system_prompt": "You generate code",
                    "user_prompt": "Create the step definitions",
                    "prefill": "import { Given } from '@cucumber/cucumber';",
                    "response_text": "Given('demo', async function () {});",
                    "response_chars": 37,
                    "metadata": {"mode": "generation"},
                    "tool_results": {"repo_context": {"output": "..."}} ,
                }
            ],
        }
    ]

    trace = pipeline._build_result_trace(result)

    assert trace["planning"]["llm_trace"][0]["prompt"]["system"] == "You are the planner"
    assert trace["planning"]["llm_trace"][0]["response"]["text"] == "{\"target_file\":\"demo.steps.ts\"}"
    assert trace["trajectory"][0]["attempt"] == 1
    assert trace["trajectory"][0]["llm_trace"][0]["prompt"]["user"] == "Create the step definitions"
    assert trace["trajectory"][0]["llm_trace"][0]["response"]["text"] == "Given('demo', async function () {});"
    assert trace["planning"]["tool_trace"]["tool_sequence"] == ["inspect_project"]
    assert trace["trajectory"][0]["tool_trace"]["tool_sequence"] == ["read_file", "search_repo"]
    assert trace["trajectory"][0]["tool_trace"]["events"][0]["arguments"] == {"path": "features/demo.feature"}
    assert trace["tool_trace"]["totals"]["total_calls"] == 3

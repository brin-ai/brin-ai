import json

from src.agents.project_tools import (
    dependency_resolution_tool,
    error_classification_tool,
    extract_scenario_steps_tool,
    language_guard_tool,
    patch_scope_tool,
)


def _loads(payload: str) -> dict:
    return json.loads(payload)


def test_extract_scenario_steps_tool_returns_exact_steps():
    feature = """
Feature: Login
  Scenario: successful login
    Given user exists
    When user submits valid credentials
    Then dashboard is shown
"""
    data = _loads(
        extract_scenario_steps_tool.invoke(
            {"feature_content": feature, "scenario_name": "successful login"}
        )
    )
    assert data["steps_count"] == 3
    assert data["steps"][0] == "Given user exists"


def test_extract_scenario_steps_tool_preserves_and_keyword_from_gherkin():
    feature = """
Feature: Edit page
  Scenario: admin edits page
    Given I am signed in
    And I visit the home page
    Then I should see "Edit"
"""
    data = _loads(
        extract_scenario_steps_tool.invoke(
            {"feature_content": feature, "scenario_name": "admin edits page"}
        )
    )
    assert data["steps"][1] == "And I visit the home page"


def test_dependency_resolution_tool_returns_candidates_for_nodejs():
    deps_context = "Dependencies: @cucumber/cucumber supertest chai axios"
    data = _loads(
        dependency_resolution_tool.invoke(
            {"language": "nodejs", "deps_context": deps_context}
        )
    )
    assert "supertest" in data["http_candidates"] or "axios" in data["http_candidates"]
    assert "chai" in data["assertion_candidates"]


def test_error_classification_tool_detects_missing_module():
    log_text = "Error: Cannot find module 'axios-mock'"
    data = _loads(error_classification_tool.invoke({"error_log": log_text}))
    assert data["primary_category"] in {"missing_module", "generic_error"}
    assert "axios-mock" in "".join(data.get("missing_modules", []))


def test_language_guard_tool_flags_wrong_language():
    code = "import { Given } from '@cucumber/cucumber';"
    data = _loads(
        language_guard_tool.invoke(
            {"code": code, "expected_language": "ruby"}
        )
    )
    assert data["valid"] is False
    assert data["errors"]


def test_patch_scope_tool_extracts_scoped_chunk():
    code = "\n".join(f"line {i}" for i in range(1, 101))
    log_text = "SyntaxError at line 50: unexpected token"
    data = _loads(
        patch_scope_tool.invoke(
            {"current_code": code, "error_log": log_text, "radius_lines": 5}
        )
    )
    assert data["line_hint"] == 50
    assert "line 50" in data["scope"]

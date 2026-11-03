import json

from src.agents.project_tools import (
    assertion_plan_tool,
    dependency_resolution_tool,
    error_classification_tool,
    extract_scenario_steps_tool,
    focal_context_tool,
    language_guard_tool,
    patch_scope_tool,
    project_step_examples_tool,
    select_correction_tool_names,
    select_generation_tool_names,
    select_planning_tool_names,
    step_coverage_tool,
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


def test_extract_scenario_steps_tool_includes_background_steps_for_target_scenario():
    feature = """
Feature: Books
  Background:
    Given a book exists
    And an author exists

  Scenario: list books
    When I request "/books"
    Then I should see the collection
"""
    data = _loads(
        extract_scenario_steps_tool.invoke(
            {"feature_content": feature, "scenario_name": "list books"}
        )
    )
    assert data["steps_count"] == 4
    assert data["steps"][0] == "Given a book exists"
    assert data["steps"][1] == "And an author exists"


def test_extract_scenario_steps_tool_keeps_background_after_datatable():
    feature = """
Feature: Password retrieval
  Background:
    Given the following organisations exist:
      | name     | email       |
      | Friendly | f@example.com |

    Given the following users are registered:
      | email                  | password |
      | registered@example.com | pppppppp |

    And cookies are approved

  Scenario Outline: Retrieving passwords
    When I fill in "user_retrieval_email" with "<email>" within the main body
    Then I should be on the <page>

  Examples:
    | email                  | page      |
    | registered@example.com | home page |
"""
    data = _loads(
        extract_scenario_steps_tool.invoke(
            {"feature_content": feature, "scenario_name": "Retrieving passwords"}
        )
    )

    assert data["steps_count"] == 5
    assert data["steps"][:3] == [
        "Given the following organisations exist: [DataTable]",
        "Given the following users are registered: [DataTable]",
        "And cookies are approved",
    ]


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


def test_focal_context_tool_extracts_relevant_routes_and_identifiers():
    feature = """
Feature: Books API
  Scenario: get all books
    Given I am authenticated
    When I send a GET request to "/books"
    Then the response status code should be 200
"""
    system_code = """
## controllers/books.controller.ts
router.get('/books', booksController.listBooks);
export class BooksController {
  async listBooks(req, res) {
    return res.status(200).json({ books: [] });
  }
}
"""
    data = _loads(
        focal_context_tool.invoke(
            {
                "feature_content": feature,
                "scenario_name": "get all books",
                "system_code_summary": system_code,
                "max_snippets": 4,
            }
        )
    )
    assert any("/books" in line for line in data["matched_routes"])
    assert "BooksController" in data["matched_identifiers"]


def test_focal_context_tool_reads_repo_context_without_target_file(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    books_repo = repo / "src" / "Contexts" / "apiApp" / "Books" / "infrastructure" / "MongoBookRepository.ts"
    books_repo.parent.mkdir(parents=True)
    books_repo.write_text(
        """
export class MongoBookRepository {
  protected collectionName(): string {
    return 'Books';
  }
}
""".strip(),
        encoding="utf-8",
    )
    target = repo / "tests" / "features" / "step_definitions" / "controller.steps.ts"
    target.parent.mkdir(parents=True)
    target.write_text("return 'SHOULD_NOT_LEAK';", encoding="utf-8")

    feature = """
Feature: Books API
  Scenario: get all books
    Given an authenticated GET request to "/api/v1/Books"
    Then the response status code should be 200
"""
    data = _loads(
        focal_context_tool.invoke(
            {
                "feature_content": feature,
                "scenario_name": "get all books",
                "system_code_summary": "",
                "repo_path": str(repo),
                "target_file": str(target),
                "max_snippets": 6,
            }
        )
    )

    assert any("MongoBookRepository.ts" in line for line in data["repo_context_lines"])
    assert any("return 'Books'" in line for line in data["repo_context_lines"])
    assert "SHOULD_NOT_LEAK" not in data["concise_context"]


def test_project_step_examples_tool_returns_project_patterns(tmp_path):
    step_dir = tmp_path / "features" / "step_definitions"
    step_dir.mkdir(parents=True)

    (step_dir / "books_steps.rb").write_text(
        """
# frozen_string_literal: true
require_relative '../support/api_helpers'

Given /^a book exists$/ do
  @book_id = create_book
end

When /^I request the books API$/ do
  @response = get_books(@book_id)
end
""".strip(),
        encoding="utf-8",
    )
    (step_dir / "authors_steps.rb").write_text(
        """
# frozen_string_literal: true
require_relative '../support/api_helpers'

Then /^the author response should be successful$/ do
  expect(@response.status).to eq(200)
end
""".strip(),
        encoding="utf-8",
    )

    data = _loads(
        project_step_examples_tool.invoke(
            {
                "repo_path": str(tmp_path),
                "target_file": str(step_dir / "new_steps.rb"),
                "language": "ruby",
                "feature_content": """
Feature: Books API
  Scenario: request books
    When I request the books API
    Then the response is successful
""",
                "scenario_name": "request books",
                "max_examples": 3,
            }
        )
    )

    assert data["example_count"] == 2
    assert any(example["path"].endswith("books_steps.rb") for example in data["examples"])
    assert any("frozen_string_literal" in example["signals"] for example in data["examples"])
    assert any("instance_state" in example["signals"] for example in data["examples"])
    books_example = next(
        example for example in data["examples"]
        if example["path"].endswith("books_steps.rb")
    )
    assert books_example["read_file_hint"] == {
        "tool": "repo_navigation_tool",
        "action": "read_file",
        "path": books_example["path"],
    }
    assert any("book exists" in pattern["pattern"] for pattern in books_example["step_patterns"])
    assert data["recommended_reads"][0]["action"] == "read_file"
    assert data["recommended_reads"][0]["tool"] == "repo_navigation_tool"
    assert "# frozen_string_literal: true" in data["common_signature_lines"]
    assert any("Ruby step files commonly start" in hint for hint in data["style_hints"])


def test_project_step_examples_tool_prefers_real_step_files_over_snapshot_targets(tmp_path):
    current_steps = tmp_path / "current_scenario" / "features" / "step_definitions"
    current_steps.mkdir(parents=True)
    other_steps = tmp_path / "other_scenario" / "features" / "step_definitions"
    other_steps.mkdir(parents=True)
    duplicate_steps = tmp_path / "duplicate_scenario" / "features" / "step_definitions"
    duplicate_steps.mkdir(parents=True)
    snapshot_steps = tmp_path / "answer_like_scenario" / "features" / "step_definitions"
    snapshot_steps.mkdir(parents=True)

    editing = """
# frozen_string_literal: true

When 'I double click on the item' do
  find('ul.todo-list > li div.view label').double_click
end

When 'I enter {string} in the edit form for the item' do |text|
  find('ul.todo-list > li.editing input.edit').set(text)
end
""".strip()
    (other_steps / "editing.rb").write_text(editing, encoding="utf-8")
    (duplicate_steps / "editing.rb").write_text(editing, encoding="utf-8")
    (current_steps / "new_todo.rb").write_text(
        """
# frozen_string_literal: true

When 'I enter {string} in the new todo form' do |text|
  find('input.new-todo').set(text)
end

Then 'I should see the new todo form focussed' do
  expect(page).to have_selector('input.new-todo')
end
""".strip(),
        encoding="utf-8",
    )
    (current_steps / "clear_completed_button.rb").write_text(
        """
# frozen_string_literal: true

Given 'first two todo items are marked as complete' do
  find_all('ul.todo-list > li').take(2).each { |item| item.find('input.toggle', visible: false).set(true) }
end

Then 'I should see only {int} todo items in the list' do |count|
  expect(find_all('ul.todo-list > li').length).to eq(count)
end
""".strip(),
        encoding="utf-8",
    )
    (snapshot_steps / "answer_like_scenario_snapshot_steps.rb").write_text(
        """
# frozen_string_literal: true

Given 'there are {int} todo items' do |count|
  count.times { create_todo }
end

When 'I double click on the item' do
  find('ul.todo-list > li div.view label').double_click
end

Then 'I should see {string} in the list' do |text|
  expect(page).to have_selector('ul.todo-list > li', text: text)
end
""".strip(),
        encoding="utf-8",
    )

    data = _loads(
        project_step_examples_tool.invoke(
            {
                "repo_path": str(tmp_path),
                "target_file": str(current_steps / "current_scenario_snapshot_steps.rb"),
                "language": "ruby",
                "feature_content": """
Feature: Editing a todo item
  Scenario: Removing focus from the form saves the item
    When I double click on the item
    And I enter "Updated todo item" in the edit form for the item
    Then I should see "Updated todo item" in the list
""",
                "scenario_name": "Removing focus from the form saves the item",
                "max_examples": 3,
            }
        )
    )

    paths = [example["path"] for example in data["examples"]]
    assert any(path.endswith("editing.rb") for path in paths)
    assert sum(path.endswith("editing.rb") for path in paths) == 1
    assert all("_snapshot_steps" not in path for path in paths)
    assert any(read["path"].endswith("editing.rb") for read in data["recommended_reads"])


def test_project_step_examples_tool_returns_support_hints_without_other_steps(tmp_path):
    support_dir = tmp_path / "features" / "support"
    support_dir.mkdir(parents=True)

    (support_dir / "env.rb").write_text(
        """
# frozen_string_literal: true
require 'aruba/cucumber'
require 'aruba/api'

World(Module.new do
  def flatware_process
    last_command_started
  end
end)
""".strip(),
        encoding="utf-8",
    )
    (support_dir / "aruba.rb").write_text(
        """
Aruba.configure do |config|
  config.working_directory = "tmp/aruba"
end
""".strip(),
        encoding="utf-8",
    )

    data = _loads(
        project_step_examples_tool.invoke(
            {
                "repo_path": str(tmp_path),
                "target_file": str(tmp_path / "features" / "step_definitions" / "new_steps.rb"),
                "language": "ruby",
                "feature_content": """
Feature: rspec task
  Scenario: group deprecations
    When I run flatware with "rspec"
""",
                "scenario_name": "group deprecations",
                "max_examples": 3,
            }
        )
    )

    assert data["example_count"] == 0
    assert data["support_example_count"] == 2
    assert any(example["path"].endswith("features/support/env.rb") for example in data["support_examples"])
    assert any("Aruba helpers" in hint for hint in data["support_hints"])
    assert any("working directory" in hint for hint in data["support_hints"])


def test_assertion_plan_tool_infers_status_code_oracle_for_chai():
    steps = [
        'Given I am authenticated',
        'When I send a GET request to "/books"',
        'Then the response status code should be 200',
    ]
    data = _loads(
        assertion_plan_tool.invoke(
            {
                "steps": steps,
                "language": "typescript",
                "assertion_library": "chai",
            }
        )
    )
    assert data["assertion_steps"] == ['Then the response status code should be 200']
    assert data["inferred_oracles"][0]["kind"] == "status_code"
    assert "expect(response.status).to.equal(statusCode);" == data["recommended_patterns"]["status_code"]


def test_step_coverage_tool_reports_missing_steps_and_matching_patterns():
    code = """
import { Given, Then } from '@cucumber/cucumber';

Given('I am authenticated', async function () {});
Then('the response status code should be {int}', function (statusCode) {});
""".strip()
    data = _loads(
        step_coverage_tool.invoke(
            {
                "expected_steps": [
                    "Given I am authenticated",
                    'When I send a GET request to "/books"',
                    "Then the response status code should be 200",
                ],
                "code": code,
                "language": "typescript",
            }
        )
    )
    assert data["covered_steps"] == 2
    assert data["detected_step_definitions"] == 2
    assert 'When I send a GET request to "/books"' in data["missing_steps"]


def test_select_generation_tool_names_skips_language_guard_without_code_preview():
    selected = select_generation_tool_names(
        steps=[
            "Given I am authenticated",
            "When I request /books",
            "Then I receive 200",
        ],
        system_code_summary="class BooksController { async listBooks() {} }",
        language="java",
        preview_code="",
    )

    assert "dependency_resolution_tool" in selected
    assert "extract_scenario_steps_tool" in selected
    assert "project_step_examples_tool" in selected
    assert "focal_context_tool" in selected
    assert "assertion_plan_tool" in selected
    assert "language_guard_tool" not in selected


def test_select_correction_tool_names_only_adds_language_guard_for_cross_language_signals():
    selected = select_correction_tool_names(
        expected_steps=["Given I am authenticated"],
        current_code="import { Given } from '@cucumber/cucumber';",
        error_log="SyntaxError: unexpected token",
        system_code_summary="",
        language="ruby",
    )

    assert "error_classification_tool" in selected
    assert "patch_scope_tool" in selected
    assert "step_coverage_tool" in selected
    assert "project_step_examples_tool" in selected
    assert "language_guard_tool" in selected


def test_select_planning_tool_names_skips_focal_context_without_system_code():
    selected = select_planning_tool_names(
        steps=["Given user exists", "When login happens"],
        system_code_summary="",
    )

    assert selected == [
        "extract_scenario_steps_tool",
        "dependency_resolution_tool",
        "project_step_examples_tool",
    ]

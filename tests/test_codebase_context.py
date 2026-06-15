from pathlib import Path

from src.core.codebase_context import CodebaseContextBuilder


def test_build_context_includes_project_step_patterns_and_existing_steps(tmp_path: Path):
    step_dir = tmp_path / "features" / "step_definitions"
    step_dir.mkdir(parents=True)

    (step_dir / "books_steps.rb").write_text(
        """
# frozen_string_literal: true
require_relative '../support/api_helpers'

Given /^a book exists$/ do
  @book = create_book
end
""".strip(),
        encoding="utf-8",
    )
    (step_dir / "authors_steps.rb").write_text(
        """
# frozen_string_literal: true
require_relative '../support/api_helpers'

Then /^the response should be successful$/ do
  expect(@response.status).to eq(200)
end
""".strip(),
        encoding="utf-8",
    )

    context = CodebaseContextBuilder().build_context(
        repo_path=tmp_path,
        language="ruby",
        target_file=step_dir / "generated_steps.rb",
        scenario_name="request books",
        feature_content="""
Feature: Books API
  Scenario: request books
    Given a book exists
    Then the response should be successful
""",
        max_files=3,
    )

    assert "PROJECT STEP PATTERNS:" in context
    assert "Ruby step files commonly start with `# frozen_string_literal: true`." in context
    assert "EXISTING STEP DEFINITIONS IN PROJECT:" in context
    assert "# Example from features/step_definitions/books_steps.rb:" in context
    assert "# Signature: # frozen_string_literal: true" in context


def test_build_context_includes_support_file_hints_when_project_has_no_other_steps(tmp_path: Path):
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

    target_file = tmp_path / "features" / "step_definitions" / "generated_steps.rb"
    context = CodebaseContextBuilder().build_context(
        repo_path=tmp_path,
        language="ruby",
        target_file=target_file,
        scenario_name="group deprecations",
        feature_content="""
Feature: rspec task
  Scenario: group deprecations
    When I run flatware with "rspec"
""",
        max_files=3,
    )

    assert "PROJECT SUPPORT PATTERNS:" in context
    assert "SUPPORT / HOOK FILES IN PROJECT:" in context
    assert "Aruba helpers" in context
    assert "working directory" in context
    assert "# Example from features/support/env.rb:" in context

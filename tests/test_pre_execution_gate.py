import shutil

import pytest

from src.core.pre_execution_gate import run_pre_execution_gate


def test_pre_execution_gate_blocks_import_only_output():
    code = "\n".join(
        [
            "import { Given, When, Then } from '@cucumber/cucumber';",
            "import request from 'supertest';",
            "import { expect } from 'chai';",
            "",
            "const baseUrl = process.env.BASE_URL || 'http://localhost:3000';",
        ]
    )
    result = run_pre_execution_gate(
        code=code,
        language="nodejs",
        expected_steps=[
            "Given I am authenticated",
            "When I submit login",
            "Then I should see dashboard",
        ],
        file_extension=".ts",
    )

    assert result["should_skip_docker"] is True
    assert result["primary_blocker"] == "step_coverage"
    assert result["step_coverage"]["covered_steps"] == 0


def test_pre_execution_gate_accepts_ruby_do_syntax_when_all_steps_are_covered():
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
    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=[
            "Given I am signed in as a superadmin",
            "And I visit the home page",
            'When I follow "About Us"',
            'Then I should see a link with text "Edit"',
            'And I follow "Edit"',
            'Then I should be on the edit page for "about"',
        ],
        file_extension=".rb",
    )

    assert result["step_coverage"]["covered_steps"] == 6
    assert result["step_coverage"]["detected_step_definitions"] == 6
    assert result["should_skip_docker"] is False


def test_pre_execution_gate_auto_fixes_ruby_unmatched_closer():
    code = """
Given /^I am signed in$/ do
end)
""".strip()
    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["Given I am signed in"],
        file_extension=".rb",
    )

    assert result["syntax"]["errors"] == 0
    assert result["final_code"].splitlines()[-1] == "end"
    assert any("Removed unmatched ')'" in correction for correction in result["auto_fixes_applied"])
    assert result["should_skip_docker"] is False


def test_pre_execution_gate_auto_fixes_ruby_magic_comment_spacing_and_final_newline():
    code = "# frozen_string_literal: true\nGiven 'I am authenticated' do\nend"
    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["Given I am authenticated"],
        file_extension=".rb",
    )

    assert result["final_code"].startswith("# frozen_string_literal: true\n\nGiven")
    assert result["final_code"].endswith("\n")
    assert "Adicionada quebra de linha final" in result["auto_fixes_applied"]
    assert "Adicionada linha em branco após magic comment Ruby" in result["auto_fixes_applied"]
    assert result["should_skip_docker"] is False


def test_pre_execution_gate_moves_ruby_magic_comment_before_helpers():
    code = """
def helper
end
# frozen_string_literal: true
Given 'I am authenticated' do
end
""".strip()
    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["Given I am authenticated"],
        file_extension=".rb",
    )

    lines = result["final_code"].splitlines()
    assert lines[:3] == ["# frozen_string_literal: true", "", "def helper"]
    assert result["auto_fixes_applied"][:2] == [
        "Adicionada quebra de linha final",
        "Movido magic comment Ruby para a primeira linha",
    ]
    assert result["should_skip_docker"] is False


def test_pre_execution_gate_wraps_execute_script_js_for_rubocop_line_length(tmp_path):
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    steps_dir = tmp_path / "features" / "step_definitions"
    steps_dir.mkdir(parents=True)
    target_file = steps_dir / "removing_focus_steps.rb"
    code = (
        "When('removing focus saves the item') do\n"
        "  page.execute_script(\n"
        "    'arguments[0].focus(); arguments[0].value = arguments[1]; arguments[0].dispatchEvent(new Event(\"input\", { bubbles: true }));',\n"
        "    find('#item')\n"
        "  )\n"
        "end\n"
    )
    target_file.write_text(code, encoding="utf-8")

    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["When removing focus saves the item"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        persist_auto_fixes=False,
    )

    assert "<<~'JS'," in result["final_code"]
    assert all(len(line) <= 80 for line in result["final_code"].splitlines())
    assert any("Layout/LineLength" in fix for fix in result["auto_fixes_applied"])
    assert result["should_skip_docker"] is False


def test_pre_execution_gate_wraps_ruby_visit_ternary_for_rubocop_line_length(tmp_path):
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    code = (
        "Given('I am on the TodoMVC page') do\n"
        "  visit ENV['TODOMVC_TEST_APP_URL'].to_s.strip.empty? ? '/' : ENV['TODOMVC_TEST_APP_URL']\n"
        "end\n"
    )

    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["Given I am on the TodoMVC page"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(tmp_path / "features" / "step_definitions" / "steps.rb"),
        persist_auto_fixes=False,
    )

    assert "visit(\n    if ENV['TODOMVC_TEST_APP_URL'].to_s.strip.empty?" in result["final_code"]
    assert all(len(line) <= 80 for line in result["final_code"].splitlines())
    assert any("Layout/LineLength" in fix for fix in result["auto_fixes_applied"])
    assert result["should_skip_docker"] is False


def test_pre_execution_gate_wraps_execute_script_inline_if_for_line_length(tmp_path):
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    code = (
        "When('I click on the page footer') do\n"
        "  page.execute_script(\n"
        "    'if (document.activeElement && document.activeElement.blur) { document.activeElement.blur(); }'\n"
        "  )\n"
        "end\n"
    )

    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["When I click on the page footer"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(tmp_path / "features" / "step_definitions" / "steps.rb"),
        persist_auto_fixes=False,
    )

    assert "<<~'JS'" in result["final_code"]
    assert "document.activeElement.blur();" in result["final_code"]
    assert all(len(line) <= 80 for line in result["final_code"].splitlines())
    assert any("Layout/LineLength" in fix for fix in result["auto_fixes_applied"])
    assert result["should_skip_docker"] is False


def test_pre_execution_gate_wraps_inline_execute_script_if_for_line_length(tmp_path):
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    code = (
        "When('I click on the page footer') do\n"
        "  page.execute_script('if (document.activeElement) { document.activeElement.blur(); }')\n"
        "end\n"
    )

    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["When I click on the page footer"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(tmp_path / "features" / "step_definitions" / "steps.rb"),
        persist_auto_fixes=False,
    )

    assert "page.execute_script(<<~'JS')" in result["final_code"]
    assert "document.activeElement.blur();" in result["final_code"]
    assert all(len(line) <= 80 for line in result["final_code"].splitlines())
    assert any("Layout/LineLength" in fix for fix in result["auto_fixes_applied"])
    assert result["should_skip_docker"] is False


def test_pre_execution_gate_wraps_interpolated_execute_script_for_line_length(tmp_path):
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    code = (
        "When('I enter text in the edit form') do\n"
        "  text = 'Updated todo item'\n"
        '  page.execute_script("var el = document.querySelector('
        "'ul.todo-list > li.editing input.edit'); if (el) { el.focus(); "
        "el.value = #{text.inspect}; el.dispatchEvent(new Event('input', "
        '{ bubbles: true })); }")\n'
        "end\n"
    )

    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["When I enter text in the edit form"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(tmp_path / "features" / "step_definitions" / "steps.rb"),
        persist_auto_fixes=False,
    )

    assert "page.execute_script(<<~JS)" in result["final_code"]
    assert "el.value = #{text.inspect};" in result["final_code"]
    assert all(len(line) <= 80 for line in result["final_code"].splitlines())
    assert any("Layout/LineLength" in fix for fix in result["auto_fixes_applied"])
    assert result["should_skip_docker"] is False


def test_pre_execution_gate_wraps_interpolated_execute_script_arg(tmp_path):
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    code = (
        "When('I enter text in the edit form') do\n"
        "  page.execute_script(\n"
        '    "var el = document.querySelector('
        "'ul.todo-list > li.editing input.edit'); if (el) { el.focus(); "
        "el.value = #{text.inspect}; el.dispatchEvent(new Event('input', "
        '{ bubbles: true })); }"\n'
        "  )\n"
        "end\n"
    )

    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["When I enter text in the edit form"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(tmp_path / "features" / "step_definitions" / "steps.rb"),
        persist_auto_fixes=False,
    )

    assert "<<~JS" in result["final_code"]
    assert "el.value = #{text.inspect};" in result["final_code"]
    assert all(len(line) <= 80 for line in result["final_code"].splitlines())
    assert any("Layout/LineLength" in fix for fix in result["auto_fixes_applied"])
    assert result["should_skip_docker"] is False


def test_pre_execution_gate_blocks_ruby_step_over_block_length(tmp_path):
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    body = "\n".join(f"  value_{idx} = {idx}" for idx in range(26))
    code = f"When('I double click on the item') do\n{body}\nend\n"

    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["When I double click on the item"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(tmp_path / "features" / "step_definitions" / "steps.rb"),
    )

    assert result["should_skip_docker"] is True
    assert result["primary_blocker"] == "lint"
    assert result["project_checks"]["lint"]["origin"] == "deterministic_ruby_metrics"
    assert "Metrics/BlockLength" in result["blocking_reasons"][0]["issues"][0]
    assert "Block has too many lines. [26/25]" in result["blocking_reasons"][0]["issues"][0]


def test_pre_execution_gate_blocks_empty_ruby_rescue_for_suppressed_exception(tmp_path):
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    code = (
        "When('I clear the edit form') do\n"
        "  begin\n"
        "    find('input.edit').set('')\n"
        "  rescue StandardError\n"
        "  end\n"
        "end\n"
    )

    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["When I clear the edit form"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(tmp_path / "features" / "step_definitions" / "steps.rb"),
    )

    assert result["should_skip_docker"] is True
    assert result["primary_blocker"] == "lint"
    assert result["project_checks"]["lint"]["origin"] == "deterministic_ruby_lint"
    assert "Lint/SuppressedException" in result["blocking_reasons"][0]["issues"][0]


def test_pre_execution_gate_does_not_block_ruby_on_heuristic_only_issue():
    # `require foo` (sem aspas) é sinalizado pela heurística de regex, mas é SINTAXE
    # Ruby VÁLIDA (o erro é de runtime, não de sintaxe). Sob "Docker é a fonte de
    # verdade" a heurística virou advisory: não bloqueia. O parser real (ruby -c) é a
    # autoridade de sintaxe — e ele também aceitaria este código.
    code = """
require foo
Given /^I am signed in$/ do
end
""".strip()
    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["Given I am signed in"],
        file_extension=".rb",
    )

    assert result["should_skip_docker"] is False
    assert not any(reason["stage"] == "syntax" for reason in result["blocking_reasons"])


def test_pre_execution_gate_blocks_broken_javascript_via_real_parser():
    # O bloqueio de sintaxe é delegado ao parser REAL (node --check para JS).
    if shutil.which("node") is None:
        pytest.skip("node indisponível: parser real de JS não pode ser exercido")
    code = "\n".join(
        [
            "const { Given } = require('@cucumber/cucumber');",
            "Given('x', async function () {",
            "  const y = (1 + ;",
            "});",
        ]
    )
    result = run_pre_execution_gate(
        code=code,
        language="nodejs",
        expected_steps=["x"],
        file_extension=".js",
    )

    assert result["should_skip_docker"] is True
    assert result["primary_blocker"] == "syntax"


def test_pre_execution_gate_flags_missing_relative_typescript_import_as_warning(tmp_path):
    steps_dir = tmp_path / "features" / "step_definitions"
    steps_dir.mkdir(parents=True)
    target_file = steps_dir / "books.steps.ts"
    code = """
import { Given } from '@cucumber/cucumber';
import { PayloadFactory } from '../PayloadFactory';

Given('I am authenticated', async function () {
  this.user = { id: 1 };
});
""".strip()

    target_file.write_text(code, encoding="utf-8")
    result = run_pre_execution_gate(
        code=code,
        language="nodejs",
        expected_steps=["Given I am authenticated"],
        file_extension=".ts",
        target_file=str(target_file),
    )

    # O resolvedor de import relativo é heurístico (não entende path alias/barrels):
    # import não resolvido é WARNING, não bloqueia. O Docker valida a resolução real.
    assert result["should_skip_docker"] is False
    assert not any(reason["stage"] == "language" for reason in result["blocking_reasons"])
    assert any("../PayloadFactory" in issue for issue in result["language"]["warning_issues"])


def test_pre_execution_gate_blocks_pending_stub_as_language_error():
    code = """
import { Given } from '@cucumber/cucumber';

Given('I am authenticated', async function () {
  return 'pending';
});
""".strip()
    result = run_pre_execution_gate(
        code=code,
        language="typescript",
        expected_steps=["Given I am authenticated"],
        file_extension=".ts",
    )

    assert result["should_skip_docker"] is True
    assert any(reason["stage"] == "language" for reason in result["blocking_reasons"])


def test_pre_execution_gate_blocks_ruby_useless_assignment(tmp_path):
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    target_file = tmp_path / "features" / "step_definitions" / "steps.rb"
    target_file.parent.mkdir(parents=True)
    code = (
        "When('removing focus saves the item') do\n"
        "  edit = find('li.editing .edit', visible: true)\n"
        "  page.execute_script('document.activeElement.blur()')\n"
        "end\n"
    )

    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["When removing focus saves the item"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        persist_auto_fixes=False,
    )

    assert result["should_skip_docker"] is True
    assert result["primary_blocker"] == "lint"
    assert result["project_checks"]["lint"]["reason"] == "deterministic_rubocop_lint"
    assert "Lint/UselessAssignment" in result["project_checks"]["lint"]["output_tail"]
    assert "edit = find" in result["project_checks"]["lint"]["output_tail"]


def test_pre_execution_gate_allows_ruby_assignment_when_used(tmp_path):
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    target_file = tmp_path / "features" / "step_definitions" / "steps.rb"
    target_file.parent.mkdir(parents=True)
    code = (
        "When('removing focus saves the item') do\n"
        "  edit = find('li.editing .edit', visible: true)\n"
        "  edit.send_keys(:tab)\n"
        "end\n"
    )

    result = run_pre_execution_gate(
        code=code,
        language="ruby",
        expected_steps=["When removing focus saves the item"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        persist_auto_fixes=False,
    )

    assert result["should_skip_docker"] is False
    assert result["project_checks"]["lint"]["status"] == "skipped"


def test_pre_execution_gate_blocks_typescript_assignment_to_this():
    code = """
import { BeforeAll, Given } from '@cucumber/cucumber';

BeforeAll(async function () {
  (this as any) = {};
});

Given('I am authenticated', async function () {
  this.headers = {};
});
""".strip()

    result = run_pre_execution_gate(
        code=code,
        language="typescript",
        expected_steps=["Given I am authenticated"],
        file_extension=".ts",
    )

    assert result["should_skip_docker"] is True
    assert result["primary_blocker"] == "language"
    assert any("Invalid assignment to TypeScript" in issue for issue in result["language"]["issues"])


def test_pre_execution_gate_blocks_java_public_class_name_mismatch():
    code = """
package org.example;

import io.cucumber.java.en.Given;

public class WrongFeature {
    @Given("bidding is enabled")
    public void biddingIsEnabled() {
    }
}
""".strip()
    result = run_pre_execution_gate(
        code=code,
        language="java",
        expected_steps=["Given bidding is enabled"],
        file_extension=".java",
        target_file="/tmp/code/src/test/java/org/example/BiddingFeature.java",
    )

    assert result["should_skip_docker"] is True
    assert result["primary_blocker"] == "language"
    assert any("BiddingFeature" in issue for issue in result["language"]["issues"])


def test_pre_execution_gate_blocks_java_missing_package_declaration():
    code = """
import io.cucumber.java.en.Given;

public class BiddingFeature {
    @Given("bidding is enabled")
    public void biddingIsEnabled() {
    }
}
""".strip()
    result = run_pre_execution_gate(
        code=code,
        language="java",
        expected_steps=["Given bidding is enabled"],
        file_extension=".java",
        target_file="/tmp/code/src/test/java/org/example/BiddingFeature.java",
    )

    assert result["should_skip_docker"] is True
    assert result["primary_blocker"] == "language"
    assert any("package org.example;" in issue for issue in result["language"]["issues"])


def test_pre_execution_gate_accepts_esm_imports_in_typescript_when_steps_are_covered():
    code = """
import { Given, When, Then } from '@cucumber/cucumber';
import request from 'supertest';
import { expect } from 'chai';

let response;

Given('a POST request to {string}', async function (endpoint) {
  response = await request(this.app).post(endpoint).send({});
});

When('the request is sent', async function () {
  // Request was sent in Given
});

Then('the response status code should be {int}', function (statusCode) {
  expect(response.status).to.equal(statusCode);
});
""".strip()
    result = run_pre_execution_gate(
        code=code,
        language="nodejs",
        expected_steps=[
            'Given a POST request to "/register"',
            "When the request is sent",
            "Then the response status code should be 201",
        ],
        file_extension=".ts",
    )

    assert result["compilation"]["status"] == "skipped"
    assert not any(reason["stage"] == "compilation" for reason in result["blocking_reasons"])


def test_pre_execution_gate_accepts_typescript_type_syntax_when_steps_are_covered():
    code = """
import { Given, When, Then, World } from '@cucumber/cucumber';
import request, { Response } from 'supertest';
import { expect } from 'chai';

interface CustomWorld extends World {
  response: Response | null;
}

type ApiPayload = Record<string, unknown>;

const baseUrl = process.env.BASE_URL || 'http://localhost:3000';

Given('a POST request to {string} with body', async function (this: CustomWorld, endpoint: string, body: ApiPayload) {
  this.response = await request(baseUrl).post(endpoint).send(body);
});

When('the request is sent', async function () {
  // Request was sent in Given
});

Then('the response status code should be {int}', function (this: CustomWorld, statusCode: number) {
  expect(this.response?.status).to.equal(statusCode);
});
""".strip()
    result = run_pre_execution_gate(
        code=code,
        language="nodejs",
        expected_steps=[
            'Given a POST request to "/api/v1/Auth/register" with body',
            "When the request is sent",
            "Then the response status code should be 201",
        ],
        file_extension=".ts",
    )

    assert result["compilation"]["status"] == "skipped"
    assert not any(reason["stage"] == "compilation" for reason in result["blocking_reasons"])


def test_pre_execution_gate_accepts_multiline_typescript_continuations_when_steps_are_covered():
    code = """
import { Given, When, Then } from '@cucumber/cucumber';
import request from 'supertest';
import { expect } from 'chai';

const defaultPayload =
  {
    title: 'Clean Code',
    metadata: {
      source: 'bdd',
    },
  };

Given('a POST request to {string} with body', async function (path: string) {
  this.response = await request('http://localhost:3000')
    .post(path)
    .send(defaultPayload);
});

When('the request is sent', async function () {
  // Request was sent in Given
});

Then('the response status code should be {int}', function (statusCode: number) {
  expect(this.response.status).to.equal(statusCode);
});
""".strip()
    result = run_pre_execution_gate(
        code=code,
        language="nodejs",
        expected_steps=[
            'Given a POST request to "/books" with body',
            "When the request is sent",
            "Then the response status code should be 201",
        ],
        file_extension=".ts",
    )

    assert result["compilation"]["status"] == "skipped"
    assert result["syntax"]["errors"] == 0
    assert result["should_skip_docker"] is False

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
    assert any("Removido ')'" in correction for correction in result["auto_fixes_applied"])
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


def test_pre_execution_gate_logs_python_missing_colon_without_blocking():
    code = """
from behave import given

@given('I am authenticated')
def step_impl(context)
    context.user = 'ok'
""".strip()
    result = run_pre_execution_gate(
        code=code,
        language="python",
        expected_steps=["Given I am authenticated"],
        file_extension=".py",
    )

    assert result["should_skip_docker"] is False
    assert result["primary_blocker"] is None
    # A heurística ainda DETECTA o problema, mas agora como sinal advisory (warning),
    # não como erro bloqueante.
    assert result["syntax"]["warnings"] >= 1
    assert not any(reason["stage"] == "syntax" for reason in result["blocking_reasons"])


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

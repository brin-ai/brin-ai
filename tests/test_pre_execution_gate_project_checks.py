import json
import textwrap
from types import SimpleNamespace

from src.core.pre_execution_gate import run_pre_execution_gate
from src.core.pre_execution_checks import infer_pre_execution_checks


def _valid_typescript_steps() -> str:
    return textwrap.dedent(
        """
        import { Given, When, Then } from '@cucumber/cucumber';
        import { expect } from 'chai';

        let response;

        Given('I am authenticated', async function () {
          response = { status: 200 };
        });

        When('I submit login', async function () {
          response = { status: 200 };
        });

        Then('I should see dashboard', function () {
          expect(response.status).to.equal(200);
        });
        """
    ).strip()


def _write_node_repo(tmp_path, *, lint_exit: int = 0, typecheck_exit: int = 0):
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    for name, exit_code in {
        "lint_check.py": lint_exit,
        "typecheck_check.py": typecheck_exit,
    }.items():
        (scripts_dir / name).write_text(
            "import sys\n"
            f"print('{name} ran')\n"
            f"sys.exit({exit_code})\n",
            encoding="utf-8",
        )

    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "name": "bdd-checks",
                "scripts": {
                    "lint": "python3 scripts/lint_check.py",
                    "typecheck": "python3 scripts/typecheck_check.py",
                },
            }
        ),
        encoding="utf-8",
    )

    feature_dir = tmp_path / "features"
    steps_dir = feature_dir / "step_definitions"
    steps_dir.mkdir(parents=True, exist_ok=True)

    (feature_dir / "login.feature").write_text(
        textwrap.dedent(
            """
            Feature: Login
              Scenario: successful login
                Given I am authenticated
                When I submit login
                Then I should see dashboard
            """
        ).strip(),
        encoding="utf-8",
    )

    target_file = steps_dir / "login_steps.ts"
    target_file.write_text(_valid_typescript_steps(), encoding="utf-8")
    return target_file


def test_pre_execution_gate_skips_inferred_project_lint(tmp_path):
    target_file = _write_node_repo(tmp_path, typecheck_exit=7)
    result = run_pre_execution_gate(
        code=_valid_typescript_steps(),
        language="nodejs",
        expected_steps=[
            "Given I am authenticated",
            "When I submit login",
            "Then I should see dashboard",
        ],
        file_extension=".ts",
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        scenario_name="successful login",
        enable_host_project_checks=True,
    )

    assert result["should_skip_docker"] is False
    assert result["project_checks"]["lint"]["status"] == "skipped"
    assert result["project_checks"]["lint"]["reason"] == "docker_is_source_of_truth"
    assert "typecheck" not in result["project_checks"]
    stage_names = [stage["name"] for stage in result["stages"]]
    assert "lint" in stage_names
    assert "typecheck" not in stage_names
    assert "focused_tests" not in stage_names


def test_pre_execution_gate_does_not_block_when_inferred_lint_fails(tmp_path):
    target_file = _write_node_repo(tmp_path, lint_exit=2)
    result = run_pre_execution_gate(
        code=_valid_typescript_steps(),
        language="nodejs",
        expected_steps=[
            "Given I am authenticated",
            "When I submit login",
            "Then I should see dashboard",
        ],
        file_extension=".ts",
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        scenario_name="successful login",
        enable_host_project_checks=True,
    )

    assert result["should_skip_docker"] is False
    assert result["primary_blocker"] is None
    assert not any(reason["stage"] == "lint" for reason in result["blocking_reasons"])
    assert result["project_checks"]["lint"]["status"] == "skipped"
    assert result["project_checks"]["lint"]["reason"] == "docker_is_source_of_truth"


def test_pre_execution_gate_skips_host_lint_by_default_for_snapshots(tmp_path):
    target_file = _write_node_repo(tmp_path, lint_exit=2)
    result = run_pre_execution_gate(
        code=_valid_typescript_steps(),
        language="nodejs",
        expected_steps=[
            "Given I am authenticated",
            "When I submit login",
            "Then I should see dashboard",
        ],
        file_extension=".ts",
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        scenario_name="successful login",
    )

    assert result["should_skip_docker"] is False
    assert result["project_checks"]["lint"]["status"] == "skipped"
    assert result["project_checks"]["lint"]["reason"] == "docker_is_source_of_truth"


def test_infer_node_checks_prefers_local_wrapper_for_tool_scripts(tmp_path):
    target_file = _write_node_repo(tmp_path)
    node_bin = tmp_path / "node_modules" / ".bin"
    node_bin.mkdir(parents=True, exist_ok=True)
    (node_bin / "eslint").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "name": "bdd-checks",
                "scripts": {
                    "lint": "eslint features/step_definitions",
                },
            }
        ),
        encoding="utf-8",
    )

    checks = infer_pre_execution_checks(
        str(tmp_path),
        "nodejs",
        target_file=str(target_file),
        scenario_name="successful login",
    )

    assert checks["lint"].command.startswith("node_modules/.bin/eslint")


def test_pre_execution_gate_skips_node_lint_when_local_tooling_is_unavailable(tmp_path, monkeypatch):
    target_file = _write_node_repo(tmp_path)

    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "name": "bdd-checks",
                "scripts": {
                    "lint": "eslint features/step_definitions",
                },
            }
        ),
        encoding="utf-8",
    )

    def _fake_run(*_args, **_kwargs):
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr=(
                "Error: Failed to load plugin '@typescript-eslint' declared in '.eslintrc': "
                "Cannot find module '@typescript-eslint/eslint-plugin'\n"
            ),
        )

    monkeypatch.setattr("src.core.pre_execution_checks.subprocess.run", _fake_run)

    result = run_pre_execution_gate(
        code=_valid_typescript_steps(),
        language="nodejs",
        expected_steps=[
            "Given I am authenticated",
            "When I submit login",
            "Then I should see dashboard",
        ],
        file_extension=".ts",
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        scenario_name="successful login",
        enable_host_project_checks=True,
    )

    assert result["should_skip_docker"] is False
    assert result["project_checks"]["lint"]["status"] == "skipped"
    assert result["project_checks"]["lint"]["reason"] == "docker_is_source_of_truth"


def _valid_ruby_steps() -> str:
    return textwrap.dedent(
        """
        Given 'I am authenticated' do
        end
        """
    ).strip()


def _write_ruby_repo(tmp_path, *, with_rubocop_binstub: bool = False):
    (tmp_path / "Gemfile").write_text(
        textwrap.dedent(
            """
            source 'https://rubygems.org'
            gem 'cucumber'
            gem 'rubocop'
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    feature_dir = tmp_path / "features"
    steps_dir = feature_dir / "step_definitions"
    steps_dir.mkdir(parents=True, exist_ok=True)
    (feature_dir / "login.feature").write_text(
        textwrap.dedent(
            """
            Feature: Login
              Scenario: successful login
                Given I am authenticated
            """
        ).strip(),
        encoding="utf-8",
    )

    target_file = steps_dir / "login_steps.rb"
    target_file.write_text(_valid_ruby_steps(), encoding="utf-8")

    if with_rubocop_binstub:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "rubocop").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

    return target_file


def test_pre_execution_gate_skips_generic_ruby_lint_without_local_entrypoint(tmp_path, monkeypatch):
    target_file = _write_ruby_repo(tmp_path)

    result = run_pre_execution_gate(
        code=_valid_ruby_steps(),
        language="ruby",
        expected_steps=["Given I am authenticated"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        scenario_name="successful login",
        enable_host_project_checks=True,
    )

    assert result["should_skip_docker"] is False
    assert result["project_checks"]["lint"]["status"] == "skipped"
    assert result["project_checks"]["lint"]["reason"] == "docker_is_source_of_truth"
    lint_stage = next(stage for stage in result["stages"] if stage["name"] == "lint")
    assert lint_stage["status"] == "skipped"
    assert lint_stage["summary"] == "lint local ignorado; Docker e a fonte de verdade neste fluxo"


def test_pre_execution_gate_ignores_real_ruby_lint_failures(tmp_path, monkeypatch):
    target_file = _write_ruby_repo(tmp_path, with_rubocop_binstub=True)

    def _fake_run(*_args, **_kwargs):
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="features/step_definitions/login_steps.rb:1:1: C: Style/FrozenStringLiteralComment: Missing frozen string literal comment.\n",
        )

    monkeypatch.setattr("src.core.pre_execution_checks.subprocess.run", _fake_run)

    result = run_pre_execution_gate(
        code=_valid_ruby_steps(),
        language="ruby",
        expected_steps=["Given I am authenticated"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        scenario_name="successful login",
        enable_host_project_checks=True,
    )

    assert result["should_skip_docker"] is False
    assert result["primary_blocker"] is None
    assert result["project_checks"]["lint"]["status"] == "skipped"
    assert result["project_checks"]["lint"]["reason"] == "docker_is_source_of_truth"


def test_pre_execution_gate_can_lint_temporary_candidate_and_restore_target(tmp_path, monkeypatch):
    target_file = _write_ruby_repo(tmp_path, with_rubocop_binstub=True)
    original = _valid_ruby_steps()
    candidate = "Given 'I am authenticated' do\n  bad_line\nend\n"

    def _fake_run(*_args, **kwargs):
        current = (tmp_path / "features" / "step_definitions" / "login_steps.rb").read_text(encoding="utf-8")
        assert kwargs["cwd"] == str(tmp_path)
        return SimpleNamespace(
            returncode=1 if "bad_line" in current else 0,
            stdout="",
            stderr="features/step_definitions/login_steps.rb:2:3: C: Lint/UselessAssignment: lint saw candidate\n",
        )

    monkeypatch.setattr("src.core.pre_execution_checks.subprocess.run", _fake_run)

    result = run_pre_execution_gate(
        code=candidate,
        language="ruby",
        expected_steps=["Given I am authenticated"],
        file_extension=".rb",
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        scenario_name="successful login",
        enable_host_project_checks=True,
        persist_auto_fixes=False,
        write_candidate_for_project_checks=True,
    )

    assert result["should_skip_docker"] is False
    assert result["primary_blocker"] is None
    assert result["project_checks"]["lint"]["status"] == "skipped"
    assert result["project_checks"]["lint"]["reason"] == "docker_is_source_of_truth"
    assert target_file.read_text(encoding="utf-8") == original


def _valid_java_steps() -> str:
    return textwrap.dedent(
        """
        package org.example;

        import io.cucumber.java.en.Given;

        public class LoginSteps {
            @Given("I am authenticated")
            public void i_am_authenticated() {
            }
        }
        """
    ).strip()


def test_infer_java_checks_prefers_maven_wrapper_for_spotless(tmp_path):
    src_dir = tmp_path / "src" / "test" / "java" / "org" / "example"
    src_dir.mkdir(parents=True, exist_ok=True)
    target_file = src_dir / "LoginSteps.java"
    target_file.write_text(_valid_java_steps(), encoding="utf-8")
    (tmp_path / "mvnw").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (tmp_path / "pom.xml").write_text(
        textwrap.dedent(
            """
            <project>
              <build>
                <plugins>
                  <plugin>
                    <artifactId>spotless-maven-plugin</artifactId>
                  </plugin>
                </plugins>
              </build>
            </project>
            """
        ).strip(),
        encoding="utf-8",
    )

    checks = infer_pre_execution_checks(
        str(tmp_path),
        "java",
        target_file=str(target_file),
        scenario_name="successful login",
    )

    assert checks["lint"].command == "./mvnw -q -DskipTests spotless:check"
    assert checks["lint"].origin == "pom.xml:spotless"


def test_pre_execution_gate_skips_java_lint_when_java_runtime_is_unavailable(tmp_path, monkeypatch):
    src_dir = tmp_path / "src" / "test" / "java" / "org" / "example"
    src_dir.mkdir(parents=True, exist_ok=True)
    target_file = src_dir / "LoginSteps.java"
    target_file.write_text(_valid_java_steps(), encoding="utf-8")
    (tmp_path / "mvnw").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (tmp_path / "pom.xml").write_text(
        textwrap.dedent(
            """
            <project>
              <build>
                <plugins>
                  <plugin>
                    <artifactId>spotless-maven-plugin</artifactId>
                  </plugin>
                </plugins>
              </build>
            </project>
            """
        ).strip(),
        encoding="utf-8",
    )

    def _fake_run(*_args, **_kwargs):
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="JAVA_HOME is not set.\n",
        )

    monkeypatch.setattr("src.core.pre_execution_checks.subprocess.run", _fake_run)

    result = run_pre_execution_gate(
        code=_valid_java_steps(),
        language="java",
        expected_steps=["Given I am authenticated"],
        file_extension=".java",
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        scenario_name="successful login",
        enable_host_project_checks=True,
    )

    assert result["should_skip_docker"] is False
    assert result["project_checks"]["lint"]["status"] == "skipped"
    assert result["project_checks"]["lint"]["reason"] == "docker_is_source_of_truth"

import json
import textwrap

from src.core.pre_execution_gate import run_pre_execution_gate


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


def _write_node_repo(tmp_path, *, lint_exit: int = 0, typecheck_exit: int = 0, tests_exit: int = 0):
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    for name, exit_code in {
        "lint_check.py": lint_exit,
        "typecheck_check.py": typecheck_exit,
        "focused_test_check.py": tests_exit,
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
                    "test:steps": "python3 scripts/focused_test_check.py",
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


def test_pre_execution_gate_runs_inferred_project_checks(tmp_path):
    target_file = _write_node_repo(tmp_path)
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
    assert result["project_checks"]["lint"]["status"] == "passed"
    assert result["project_checks"]["typecheck"]["status"] == "passed"
    assert result["project_checks"]["focused_tests"]["status"] == "passed"
    stage_names = [stage["name"] for stage in result["stages"]]
    assert "lint" in stage_names
    assert "typecheck" in stage_names
    assert "focused_tests" in stage_names


def test_pre_execution_gate_blocks_when_inferred_lint_fails(tmp_path):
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

    assert result["should_skip_docker"] is True
    assert result["primary_blocker"] == "lint"
    assert any(reason["stage"] == "lint" for reason in result["blocking_reasons"])
    assert result["project_checks"]["lint"]["status"] == "failed"

import json
import textwrap

from src.core.audit_logger import AuditLogger
from src.core.policy_engine import PolicyAction, PolicyEngine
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


def test_policy_engine_denies_destructive_command():
    engine = PolicyEngine()
    decision = engine.evaluate(
        PolicyAction(action_type="execute_command", command="rm -rf build")
    )

    assert decision.decision == "deny"
    assert decision.risk == "critical"


def test_pre_execution_gate_skips_policy_denied_check_and_audits(tmp_path, monkeypatch):
    audit_logger = AuditLogger(str(tmp_path / "audit"))
    monkeypatch.setattr("src.core.pre_execution_checks._AUDIT_LOGGER", audit_logger)

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "name": "unsafe-checks",
                "scripts": {
                    "lint": "rm -rf build",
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
        audit_context={"run_id": "audit-test-run", "attempt": 1},
        enable_host_project_checks=True,
    )

    assert result["should_skip_docker"] is False
    assert result["project_checks"]["lint"]["status"] == "skipped"
    assert result["project_checks"]["lint"]["reason"] == "policy_deny"

    audit_path = tmp_path / "audit" / "actions.jsonl"
    assert audit_path.exists()
    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines
    payload = json.loads(lines[-1])
    assert payload["decision"] == "deny"
    assert payload["outcome"] == "not_executed"
    assert payload["context"]["run_id"] == "audit-test-run"

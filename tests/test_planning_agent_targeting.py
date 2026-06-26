from types import SimpleNamespace

from src.agents.planning_agent import PlanningAgent
from src.core.project_analyzer import ProjectKnowledge


def _agent() -> PlanningAgent:
    return PlanningAgent.__new__(PlanningAgent)


def test_resolve_target_file_prefers_scenario_specific_file_over_shared_common(tmp_path):
    steps_dir = tmp_path / "features" / "step_definitions"
    steps_dir.mkdir(parents=True, exist_ok=True)
    shared_file = steps_dir / "common.rb"
    shared_file.write_text("Given 'shared step' do\nend\n", encoding="utf-8")

    target = _agent()._resolve_target_file(
        [{"abs_path": str(shared_file)}],
        str(tmp_path),
        SimpleNamespace(language="ruby", file_extension=".rb"),
        "Removing focus from the form saves the item",
    )

    assert target.endswith("removing_focus_from_the_form_saves_the_item_steps.rb")
    assert str(steps_dir) in target


def test_resolve_target_file_keeps_existing_specific_steps_file(tmp_path):
    steps_dir = tmp_path / "features" / "step_definitions"
    steps_dir.mkdir(parents=True, exist_ok=True)
    specific_file = steps_dir / "flatware_steps.rb"
    specific_file.write_text("Given 'specific step' do\nend\n", encoding="utf-8")

    target = _agent()._resolve_target_file(
        [{"abs_path": str(specific_file)}],
        str(tmp_path),
        SimpleNamespace(language="ruby", file_extension=".rb"),
        "group deprecations",
    )

    assert target == str(specific_file)


def test_build_system_code_summary_falls_back_to_support_files_when_snapshot_has_none(tmp_path):
    support_dir = tmp_path / "features" / "support"
    support_dir.mkdir(parents=True, exist_ok=True)
    env_file = support_dir / "env.rb"
    env_file.write_text(
        "def max_workers\n  4\nend\n",
        encoding="utf-8",
    )
    target_file = tmp_path / "features" / "step_definitions" / "demo_steps.rb"
    target_file.parent.mkdir(parents=True, exist_ok=True)

    summary = _agent()._build_system_code_summary(
        system_code_files=[],
        info=SimpleNamespace(file_extension=".rb"),
        snapshot_path=str(tmp_path),
        project_knowledge=ProjectKnowledge(
            repository="repo",
            language="ruby",
            support_files=["features/support/env.rb (support file)"],
            available_utilities={"max_workers": "max_workers() [features/support/env.rb]"},
        ),
        target_file=str(target_file),
        max_chars_per_file=400,
    )

    assert "### features/support/env.rb" in summary
    assert "Key surface:" in summary
    assert "max_workers" in summary


def test_reference_step_definitions_excludes_target_file(tmp_path):
    steps_dir = tmp_path / "features" / "step_definitions"
    steps_dir.mkdir(parents=True, exist_ok=True)
    target_file = steps_dir / "controller.steps.ts"
    other_file = steps_dir / "shared.steps.ts"

    refs = _agent()._build_reference_step_definitions(
        step_defs_files=[
            {
                "abs_path": str(target_file),
                "name": "controller.steps.ts",
                "content": "Given('ground truth target', function () {});",
            },
            {
                "abs_path": str(other_file),
                "name": "shared.steps.ts",
                "content": "Given('shared helper step', function () {});",
            },
        ],
        snapshot_path=str(tmp_path),
        target_file=str(target_file),
        file_extension=".ts",
    )

    assert "ground truth target" not in refs
    assert "shared helper step" in refs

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
        None,  # sem arquivo designado → cai na heurística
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
        None,  # sem arquivo designado → cai na heurística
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


def test_designated_snapshot_target_is_authoritative(tmp_path):
    # `step_definitions_files` é o gabarito ORIGINAL do repo (eval-only, apagado do
    # disco): não pode escolher o alvo nem virar contexto de geração. O
    # `snapshot_step_definition_file` designado é o único alvo — sempre.
    steps_dir = tmp_path / "features" / "step_definitions"
    steps_dir.mkdir(parents=True, exist_ok=True)
    designated = steps_dir / "scenario_x_snapshot_steps.rb"

    snapshot = {
        "step_definitions_files": [
            {
                "path": "features/step_definitions/item.rb",
                "name": "item.rb",
                "content": "When 'I double click on the item' do\n  @item.double_click\nend\n",
            },
        ],
        "snapshot_step_definition_file": {
            "abs_path": str(designated),
            "path": "features/step_definitions/scenario_x_snapshot_steps.rb",
            "name": "scenario_x_snapshot_steps.rb",
            "content": "GROUND TRUTH — must not leak",
        },
    }

    # 1. A entrada designada é escolhida como alvo autoritativo.
    entry = PlanningAgent._designated_target_entry(snapshot)
    assert entry is snapshot["snapshot_step_definition_file"]

    # 2. O alvo resolvido é o arquivo designado — mesmo com step_definitions_files
    #    listando item.rb (que a heurística antiga escolheria pelo termo "item").
    target = _agent()._resolve_target_file(
        entry,
        snapshot["step_definitions_files"],
        str(tmp_path),
        SimpleNamespace(language="ruby", file_extension=".rb"),
        "double click on the item",
    )
    assert target == str(designated)
    assert not target.endswith("item.rb")

    # 3. A API que vazava o gabarito (step_definitions_files → prompt) não existe mais.
    assert not hasattr(_agent(), "_build_reference_step_definitions")


def test_designated_snapshot_target_is_not_scanned_for_existing_steps(tmp_path):
    steps_dir = tmp_path / "features" / "step_definitions"
    steps_dir.mkdir(parents=True, exist_ok=True)
    target = steps_dir / "scenario_x_snapshot_steps.rb"
    target.write_text(
        "Given('there are {int} todo items') do |count|\n"
        "  @count = count\n"
        "end\n",
        encoding="utf-8",
    )

    patterns = _agent()._existing_target_step_patterns(
        snapshot_path=str(tmp_path),
        target_file=str(target),
        language="ruby",
        designated_target={"abs_path": str(target)},
    )

    assert patterns == []


def test_legacy_target_without_designated_snapshot_still_protects_existing_steps(tmp_path):
    steps_dir = tmp_path / "features" / "step_definitions"
    steps_dir.mkdir(parents=True, exist_ok=True)
    target = steps_dir / "legacy_steps.rb"
    target.write_text(
        "Given('there are {int} todo items') do |count|\n"
        "  @count = count\n"
        "end\n",
        encoding="utf-8",
    )

    patterns = _agent()._existing_target_step_patterns(
        snapshot_path=str(tmp_path),
        target_file=str(target),
        language="ruby",
        designated_target=None,
    )

    assert "there are {int} todo items" in patterns

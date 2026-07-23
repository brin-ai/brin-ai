from types import SimpleNamespace

from src.core.target_role import infer_target_role, resolve_target_role


def test_target_role_distinguishes_page_objects_from_step_definitions():
    page = infer_target_role("/tmp/features/pages/top_rated_movies.rb")
    steps = infer_target_role("/tmp/features/step_definitions/top_rated_movies.rb")

    assert page.name == "page_object"
    assert page.forbids_step_definitions is True
    assert page.requires_step_definitions is False
    assert steps.name == "step_definition"
    assert steps.requires_step_definitions is True


def test_explicit_target_role_survives_plan_deserialization_layout_changes():
    plan = SimpleNamespace(
        target_file="/tmp/generated/top_rated_movies.rb",
        target_role="page_object",
    )

    role = resolve_target_role(plan)

    assert role.name == "page_object"
    assert role.forbids_step_definitions is True

from src.core.pipeline import Pipeline


def test_should_skip_diffs_for_pending_step_categories():
    assert Pipeline._should_try_diffs_for_category("pending_step") is False
    assert Pipeline._should_try_diffs_for_category("undefined_step") is False


def test_should_try_diffs_for_other_categories():
    assert Pipeline._should_try_diffs_for_category("missing_module") is True
    assert Pipeline._should_try_diffs_for_category("syntax_error") is True
    assert Pipeline._should_try_diffs_for_category("") is True

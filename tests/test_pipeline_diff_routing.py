from src.core.pipeline import Pipeline


def test_should_try_diffs_for_pending_step_categories():
    assert Pipeline._should_try_diffs_for_category("pending_step") is True
    assert Pipeline._should_try_diffs_for_category("undefined_step") is True
    assert Pipeline._should_try_diffs_for_category("undefined_steps") is True
    assert Pipeline._should_try_diffs_for_category("undefined_steps_alt") is True


def test_should_skip_diffs_for_infra_categories():
    assert Pipeline._should_try_diffs_for_category("infra_timeout") is False
    assert Pipeline._should_try_diffs_for_category("docker_daemon_error") is False
    assert Pipeline._should_try_diffs_for_category("connection_refused") is False
    assert Pipeline._should_try_diffs_for_category("truncated_code") is False


def test_should_try_diffs_for_other_categories():
    assert Pipeline._should_try_diffs_for_category("missing_module") is True
    assert Pipeline._should_try_diffs_for_category("syntax_error") is True
    assert Pipeline._should_try_diffs_for_category("") is True

from src.core.error_analysis import AttemptRecord, ErrorAnalysis, ErrorHistory


def test_error_history_summary_includes_recent_strategies_and_outcomes():
    history = ErrorHistory()
    history.add(
        AttemptRecord(
            attempt=1,
            phase="generation",
            code="// pending",
            error_log="return 'pending'",
            analysis=ErrorAnalysis("return 'pending'"),
            correction_strategy="generation",
            failure_reason="pending_step",
            primary_blocker="pending_step",
        )
    )
    history.add(
        AttemptRecord(
            attempt=2,
            phase="correction",
            code="// collapsed",
            error_log="Undefined. Implement with the following snippet",
            analysis=ErrorAnalysis("Undefined. Implement with the following snippet"),
            correction_strategy="json_diff",
            failure_reason="step_coverage_mismatch",
            primary_blocker="step_coverage",
        )
    )

    summary = history.format_deduplicated_summary(max_chars=2000)

    assert "via `generation` -> pending_step" in summary
    assert "via `json_diff` -> step_coverage_mismatch" in summary

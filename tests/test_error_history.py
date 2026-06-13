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


def test_error_analysis_extracts_undefined_step_snippets_for_prompts():
    error_log = """
Failures:

1) Scenario: books
   ? Given a book exists
       Undefined. Implement with the following snippet:

         Given('a book exists', function () {
           return 'pending';
         });
"""
    analysis = ErrorAnalysis(error_log)

    assert analysis.undefined_step_snippets
    assert "Given('a book exists'" in analysis.undefined_step_snippets[0]
    formatted = analysis.format_for_prompt()
    assert "Use as assinaturas sugeridas abaixo como pista inicial" in formatted

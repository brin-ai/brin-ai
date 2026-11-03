from src.rag.context_builder import RAGContextBuilder
from src.rag.rag_system import CodeChunk, RetrievalResult


def _chunk(
    *,
    content: str = "Given('I open the page') do\n  visit('/x')\nend",
    language: str = "ruby",
    repository: str = "other/repo",
    feature_name: str = "open_page",
):
    return CodeChunk(
        content=content,
        language=language,
        chunk_type="step_definition",
        repository=repository,
        file_path="features/step_definitions/open_page.rb",
        feature_name=feature_name,
        scenario_name="Open page",
        feature_text="Scenario: Open page\n  Given I open the page",
        domain="ui",
    )


def _result(score: float, chunk=None):
    chunk = chunk or _chunk()
    return RetrievalResult(
        chunks=[chunk],
        scores=[score],
        query="Scenario: target\n  Given I open the page",
        total_retrieved=1,
    )


def test_step_generation_uses_low_confidence_fallback_below_normal_threshold():
    builder = RAGContextBuilder(min_similarity=0.55, low_confidence_min_similarity=0.30)

    context = builder.build_for_step_generation(
        retrieval_result=_result(0.36),
        feature_content="Scenario: target\n  Given I open the page",
        language="ruby",
    )

    assert "LOW CONFIDENCE" in context
    assert "similarity 0.36" in context
    assert "visit('/x')" in context


def test_step_generation_debug_reports_retrieved_and_used_scores():
    builder = RAGContextBuilder(min_similarity=0.55, low_confidence_min_similarity=0.30)

    debug = builder.build_for_step_generation_debug(
        retrieval_result=_result(0.86),
        feature_content="Scenario: target\n  Given I open the page",
        language="ruby",
    )

    assert debug["context"] == builder.build_for_step_generation(
        retrieval_result=_result(0.86),
        feature_content="Scenario: target\n  Given I open the page",
        language="ruby",
    )
    assert debug["retrieved_scores"] == [0.86]
    assert debug["used_scores"] == [0.86]
    assert debug["used_examples"][0]["chunks"][0]["content"].startswith("Given")


def test_step_generation_stays_noop_below_low_confidence_floor():
    builder = RAGContextBuilder(min_similarity=0.55, low_confidence_min_similarity=0.30)

    context = builder.build_for_step_generation(
        retrieval_result=_result(0.22),
        feature_content="Scenario: target\n  Given I open the page",
        language="ruby",
    )

    assert context == ""


def test_low_confidence_fallback_still_respects_language_family():
    builder = RAGContextBuilder(min_similarity=0.55, low_confidence_min_similarity=0.30)

    context = builder.build_for_step_generation(
        retrieval_result=_result(0.36, _chunk(language="java")),
        feature_content="Scenario: target\n  Given I open the page",
        language="ruby",
    )

    assert context == ""


def test_error_correction_filters_cross_language_examples():
    # Defesa em profundidade: um exemplo JS jamais entra num prompt de correção Ruby,
    # mesmo que o filtro por TAG do vector store falhe (ex.: language vazio).
    builder = RAGContextBuilder(min_similarity=0.55)
    result = _result(0.9, _chunk(language="javascript", content="const x = 1;"))

    context = builder.build_for_error_correction(result, error_message="boom", language="ruby")

    assert context == ""


def test_error_correction_keeps_same_language_examples():
    builder = RAGContextBuilder(min_similarity=0.55)

    context = builder.build_for_error_correction(_result(0.9), error_message="boom", language="ruby")

    assert "Example 1" in context
    assert "visit('/x')" in context


def test_error_correction_debug_reports_context_and_scores():
    builder = RAGContextBuilder(min_similarity=0.55)

    debug = builder.build_for_error_correction_debug(
        _result(0.9),
        error_message="boom",
        language="ruby",
    )

    assert "Example 1" in debug["context"]
    assert debug["retrieved_scores"] == [0.9]
    assert debug["used_scores"] == [0.9]
    assert debug["used_examples"][0]["content"].startswith("Given")

import pytest
from dataclasses import dataclass

from src.agents.correction_agent import CorrectionAgent
from src.core.diff_system import DiffOperation


def _agent() -> CorrectionAgent:
    # _parse_diffs_from_response não depende do estado inicializado do BaseAgent
    return CorrectionAgent.__new__(CorrectionAgent)


def test_parse_diffs_from_valid_json_array():
    raw = """
    [
      {
        "operation": "delete",
        "old_code": "require 'uri'",
        "new_code": null,
        "reason": "Remove duplicate require",
        "context_before": "require 'json'",
        "context_after": "require 'net/http'"
      }
    ]
    """

    diffs = _agent()._parse_diffs_from_response(raw)
    assert len(diffs) == 1
    assert diffs[0].operation == DiffOperation.DELETE
    assert diffs[0].old_code == "require 'uri'"


def test_parse_diffs_recovers_when_json_array_is_truncated():
    raw = """
    [
      {
        "operation": "delete",
        "old_code": "require 'uri'",
        "new_code": null,
        "reason": "Remove duplicate require",
        "context_before": "require 'json'",
        "context_after": "require 'net/http'"
      },
      {
    """

    diffs = _agent()._parse_diffs_from_response(raw)
    assert len(diffs) == 1
    assert diffs[0].operation == DiffOperation.DELETE
    assert diffs[0].old_code == "require 'uri'"


def test_parse_diffs_raises_when_no_valid_diff_can_be_recovered():
    raw = """
    [
      {
    """

    with pytest.raises(ValueError, match="Nenhum diff válido|Resposta não é JSON válido"):
        _agent()._parse_diffs_from_response(raw)


@dataclass
class _MockPlan:
    repository: str = "repo"
    scenario_name: str = "scenario"
    language: str = "nodejs"
    file_extension: str = ".ts"
    steps_to_implement: list = None
    lang_context: str = "## Linguagem\nnodejs"
    deps_context: str = "## Dependências\n@cucumber/cucumber, supertest, chai"

    def __post_init__(self):
        if self.steps_to_implement is None:
            self.steps_to_implement = ["Given x", "When y", "Then z"]


class _MockHistory:
    attempt_count = 1

    @staticmethod
    def format_deduplicated_summary(max_chars: int = 1000) -> str:
        return "No repeated failures."


class _Resp:
    def __init__(self, content: str):
        self.content = content


class _SeqLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        idx = min(self.calls - 1, len(self.responses) - 1)
        return _Resp(self.responses[idx])


class _NoJsonCaps:
    supports_json_mode = False


def test_analyze_and_diff_retries_with_compact_prompt_after_truncated_json():
    first_truncated = """```json
[
  {
    "operation": "replace",
    "old_code": "// pending step",
    "new_code": "Given('a
"""
    second_valid = """
[
  {
    "operation": "replace",
    "old_code": "// pending step",
    "new_code": "Given('a user is authenticated', function () { return true; });",
    "reason": "Implement pending step"
  }
]
"""
    llm = _SeqLLM([first_truncated, second_valid])
    agent = CorrectionAgent.__new__(CorrectionAgent)
    agent.llm = llm

    diffs = agent.analyze_and_diff(
        plan=_MockPlan(),
        current_code="// pending step",
        error_log="pending step not implemented",
        error_history=_MockHistory(),
        rag_context=None,
    )

    assert llm.calls == 2
    assert len(diffs) == 1
    assert diffs[0].operation == DiffOperation.REPLACE
    assert diffs[0].old_code == "// pending step"


def test_analyze_and_diff_without_json_mode_fails_fast_and_skips_retry():
    first_truncated = """```json
[
  {
    "operation": "replace",
    "old_code": "// pending step",
    "new_code": "Given('a
"""
    llm = _SeqLLM([first_truncated, "[]"])
    llm._brin_capabilities = _NoJsonCaps()
    agent = CorrectionAgent.__new__(CorrectionAgent)
    agent.llm = llm

    with pytest.raises(ValueError, match="fallback para outra estratégia"):
        agent.analyze_and_diff(
            plan=_MockPlan(),
            current_code="// pending step",
            error_log="pending step not implemented",
            error_history=_MockHistory(),
            rag_context=None,
        )

    assert llm.calls == 1


def test_parse_search_replace_blocks():
    raw = """
<<<<<<< SEARCH
const baseUrl = process.env.BASE_URL || 'http://localhost:3000';
=======
const baseUrl = process.env.BASE_URL || 'http://localhost:4000';
>>>>>>> REPLACE
"""
    edits = _agent()._parse_search_replace_from_response(raw)
    assert len(edits) == 1
    assert "localhost:3000" in edits[0].search
    assert "localhost:4000" in edits[0].replace

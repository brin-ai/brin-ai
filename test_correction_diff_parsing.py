import pytest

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

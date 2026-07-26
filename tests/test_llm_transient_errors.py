"""Classificação de erros transitórios do LLM para retry no MESMO modelo.

Garante que blips transitórios (timeout de leitura, rate limit, 5xx, conexão) sejam
retentáveis, mas que o budget de wall-clock e erros de lógica genuínos NÃO sejam
(retry deles seria desperdício / mascararia bug).
"""

from src.agents.agent_telemetry import _is_transient_llm_error, _max_llm_retries
from src.utils.timeout import TimeoutError as OperationTimeoutError


class _RateLimitError(Exception):
    pass


class _APITimeoutError(Exception):
    pass


def test_read_timeout_is_transient():
    assert _is_transient_llm_error(TimeoutError("The read operation timed out")) is True


def test_api_timeout_by_type_name_is_transient():
    assert _is_transient_llm_error(_APITimeoutError("request timed out")) is True


def test_rate_limit_is_transient():
    assert _is_transient_llm_error(_RateLimitError("429 Too Many Requests")) is True


def test_5xx_and_connection_errors_are_transient():
    assert _is_transient_llm_error(Exception("upstream 503 service unavailable")) is True
    assert _is_transient_llm_error(ConnectionResetError("connection reset by peer")) is True


def test_wall_clock_budget_is_not_transient():
    # OperationTimeoutError é o teto de budget do agente — retentar violaria o limite.
    assert _is_transient_llm_error(OperationTimeoutError("Operação excedeu timeout de 300s")) is False


def test_genuine_logic_error_is_not_transient():
    assert _is_transient_llm_error(ValueError("invalid ruby code")) is False


def test_transient_retry_count_is_configurable(monkeypatch):
    monkeypatch.setenv("BRIN_LLM_TRANSIENT_RETRIES", "0")
    assert _max_llm_retries() == 0

    monkeypatch.setenv("BRIN_LLM_TRANSIENT_RETRIES", "4")
    assert _max_llm_retries() == 4

    monkeypatch.setenv("BRIN_LLM_TRANSIENT_RETRIES", "invalid")
    assert _max_llm_retries() == 2

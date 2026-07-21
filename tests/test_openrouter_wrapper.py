import os

from langchain_openrouter import ChatOpenRouter as OfficialChatOpenRouter

from src.core.model_config import ModelConfig, _load_runtime_env, create_llm
from src.core.openrouter_wrapper import ChatOpenRouter


def test_openrouter_wrapper_reexports_official_class():
    assert ChatOpenRouter is OfficialChatOpenRouter


def test_create_llm_uses_langchain_openrouter(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    llm = create_llm(
        ModelConfig(model_name="openai/gpt-5-mini", provider="openrouter"),
        openrouter_url="https://openrouter.ai/api/v1",
        request_timeout=123,
    )

    assert isinstance(llm, OfficialChatOpenRouter)
    assert llm.model_name == "openai/gpt-5-mini"
    assert llm.openrouter_api_base == "https://openrouter.ai/api/v1"
    assert llm.request_timeout == 123
    assert llm.app_title == "BrinAI"
    assert llm.app_url is None
    assert llm._brin_capabilities.supports_tools is True
    assert llm._brin_capabilities.supports_json_mode is True


def test_load_runtime_env_reads_project_or_cwd_dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=dotenv-test-key\n", encoding="utf-8")

    _load_runtime_env()

    assert os.getenv("OPENROUTER_API_KEY") == "dotenv-test-key"


def test_create_llm_uses_key_loaded_from_dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=dotenv-test-key\n", encoding="utf-8")

    llm = create_llm(
        ModelConfig(model_name="openai/gpt-5-mini", provider="openrouter"),
        openrouter_url="https://openrouter.ai/api/v1",
    )

    assert llm.openrouter_api_key.get_secret_value() == "dotenv-test-key"

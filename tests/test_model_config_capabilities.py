from src.core.model_config import (
    ModelCapabilities,
    ModelConfig,
    ALL_MODELS,
    get_model_by_name,
    get_models_by_family,
    get_models_for_valid_coder_families,
    get_valid_coder_families,
    infer_family_from_model_name,
    infer_model_tier,
    infer_provider_from_model_name,
    resolve_model_selection,
    infer_specialization_from_model_name,
    resolve_model_config,
)


def test_get_model_by_name_finds_qwen_from_registry():
    model = get_model_by_name("qwen2.5-coder:14b")
    assert model is not None
    assert model.provider == "ollama"


def test_infer_provider_from_model_name_handles_gemini_and_ollama():
    assert infer_provider_from_model_name("gemini-2.5-flash") == "gemini"
    assert infer_provider_from_model_name("qwen2.5-coder:14b") == "ollama"


def test_infer_provider_from_model_name_handles_openrouter_slugs():
    assert infer_provider_from_model_name("openai/gpt-5-mini") == "openrouter"
    assert infer_provider_from_model_name("minimax/minimax-m2.5") == "openrouter"


def test_infer_family_and_specialization_for_qwen_coder():
    assert infer_family_from_model_name("qwen2.5-coder:14b") == "qwen2.5-coder"
    assert infer_specialization_from_model_name("qwen2.5-coder:14b") == "coder"
    assert infer_model_tier("qwen2.5-coder:14b") == "medium"


def test_resolve_model_config_uses_detected_ollama_capabilities(monkeypatch):
    monkeypatch.setattr(
        "src.core.model_config._detect_ollama_capabilities",
        lambda *_args, **_kwargs: ModelCapabilities(
            supports_tools=True,
            supports_json_mode=False,
            supports_prefill_assistant=True,
        ),
    )

    config = ModelConfig(model_name="qwen2.5-coder:14b", provider="ollama")
    resolved = resolve_model_config(config, ollama_url="http://localhost:11434")

    assert resolved.capabilities.supports_tools is True
    assert resolved.capabilities.supports_prefill_assistant is True


def test_resolve_model_config_keeps_gemini_tools_disabled_with_current_wrapper():
    config = ModelConfig(model_name="gemini-2.5-flash", provider="gemini")
    resolved = resolve_model_config(config)
    assert resolved.capabilities.supports_tools is False


def test_resolve_model_config_keeps_openrouter_prefill_disabled():
    config = ModelConfig(model_name="openai/gpt-5-mini", provider="openrouter")
    resolved = resolve_model_config(config)
    assert resolved.capabilities.supports_prefill_assistant is False
    assert resolved.capabilities.supports_tools is True
    assert resolved.capabilities.supports_json_mode is True


def test_valid_coder_families_require_small_medium_large():
    families = get_valid_coder_families()
    assert "qwen2.5-coder" in families
    assert families["qwen2.5-coder"]["small"] == "qwen2.5-coder:7b"
    assert families["qwen2.5-coder"]["medium"] == "qwen2.5-coder:14b"
    assert families["qwen2.5-coder"]["large"] == "qwen2.5-coder:32b"


def test_get_models_by_family_returns_ordered_tiers():
    models = get_models_by_family("qwen2.5-coder")
    assert [model.model_name for model in models] == [
        "qwen2.5-coder:7b",
        "qwen2.5-coder:14b",
        "qwen2.5-coder:32b",
    ]


def test_active_catalog_uses_requested_openrouter_models():
    assert [model.model_name for model in ALL_MODELS] == [
        "openai/gpt-5-mini",
        "minimax/minimax-m2.5",
    ]


def test_get_models_for_valid_coder_families_can_filter_single_tier():
    models = get_models_for_valid_coder_families(size="medium")
    model_names = [model.model_name for model in models]
    assert "qwen2.5-coder:14b" in model_names
    assert "codellama:13b" in model_names
    assert all(":7b" not in name and ":32b" not in name and ":34b" not in name for name in model_names)


def test_resolve_model_selection_supports_family_benchmark():
    models = resolve_model_selection(
        benchmark_valid_coder_families=True,
        family_tier="large",
        ollama_url="http://localhost:11434",
    )
    model_names = [model.model_name for model in models]
    assert "qwen2.5-coder:32b" in model_names
    assert "codellama:34b" in model_names

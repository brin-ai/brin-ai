"""
Configuração de modelos LLM para BrinAI.

Baseado em gwt-llms-research/approach para permitir execução com múltiplos
modelos categorizados por tamanho e provider.

Uso:
    from src.core.model_config import SMALL_MODELS, get_models_by_size
    
    models = get_models_by_size('small')
    for config in models:
        llm = create_llm(config)
        ...
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Dict, List, Literal
from urllib import error as urllib_error
from urllib import request as urllib_request


# ═══════════════════════════════════════════════════════════════════════════
# Types
# ═══════════════════════════════════════════════════════════════════════════

ProviderType = Literal["ollama", "gemini", "openai", "claude"]
ModelSize = Literal["small", "medium", "large", "all"]
ModelTier = Literal["small", "medium", "large", "custom"]
ModelSpecialization = Literal["coder", "general"]


# ═══════════════════════════════════════════════════════════════════════════
# ModelConfig
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ModelCapabilities:
    """Capacidades suportadas por um modelo/provider."""
    supports_tools: bool = False
    supports_json_mode: bool = False
    supports_prefill_assistant: bool = True
    max_output_tokens: int = 2048

    def to_dict(self) -> dict:
        return {
            "supports_tools": self.supports_tools,
            "supports_json_mode": self.supports_json_mode,
            "supports_prefill_assistant": self.supports_prefill_assistant,
            "max_output_tokens": self.max_output_tokens,
        }


def _infer_capabilities(provider: ProviderType, model_name: str) -> ModelCapabilities:
    model_name_lower = (model_name or "").lower()

    if provider in {"openai", "claude"}:
        return ModelCapabilities(
            supports_tools=True,
            supports_json_mode=True,
            supports_prefill_assistant=False,
            max_output_tokens=4096,
        )

    if provider == "gemini":
        # Conservador: o wrapper atual ainda não implementa tool-calling nativo.
        return ModelCapabilities(
            supports_tools=False,
            supports_json_mode=False,
            supports_prefill_assistant=False,
            max_output_tokens=2048,
        )

    # Ollama/local: prefill costuma funcionar, mas tool-calling/json-mode variam por modelo.
    max_tokens = 4096 if any(k in model_name_lower for k in ("32b", "34b")) else 3072
    supports_tools = any(
        marker in model_name_lower
        for marker in (
            "qwen2.5",
            "qwen3",
            "llama3.1",
            "llama3.2",
            "mistral-small",
            "mistral-nemo",
            "command-r",
        )
    )
    return ModelCapabilities(
        supports_tools=supports_tools,
        supports_json_mode=False,
        supports_prefill_assistant=True,
        max_output_tokens=max_tokens,
    )


def infer_provider_from_model_name(model_name: str) -> ProviderType:
    lower = (model_name or "").lower().strip()
    if lower.startswith("gemini"):
        return "gemini"
    if lower.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if lower.startswith(("claude", "anthropic/claude")):
        return "claude"
    return "ollama"


def infer_family_from_model_name(model_name: str) -> str:
    lower = (model_name or "").lower().strip()
    known_families = (
        "qwen2.5-coder",
        "qwen2.5",
        "qwen3-coder",
        "qwen3",
        "deepseek-coder-v2",
        "starcoder2",
        "codegemma",
        "codestral",
        "codellama",
        "granite-code",
        "gemini",
    )
    for family in known_families:
        if lower.startswith(family):
            return family
    return (model_name or "").split(":")[0]


def infer_specialization_from_model_name(model_name: str) -> ModelSpecialization:
    lower = (model_name or "").lower()
    coder_markers = (
        "coder",
        "codestral",
        "starcoder",
        "codegemma",
        "codellama",
        "granite-code",
    )
    return "coder" if any(marker in lower for marker in coder_markers) else "general"


def infer_model_tier(model_name: str) -> ModelTier:
    lower = (model_name or "").lower()
    match = re.search(r"(?<!\d)(\d+(?:\.\d+)?)b\b", lower)
    if not match:
        return "custom"
    try:
        size = float(match.group(1))
    except ValueError:
        return "custom"
    if size <= 8:
        return "small"
    if size <= 22:
        return "medium"
    if size >= 30:
        return "large"
    return "custom"


def _detect_ollama_capabilities(model_name: str, ollama_url: str) -> ModelCapabilities | None:
    payload = json.dumps({"model": model_name}).encode("utf-8")
    req = urllib_request.Request(
        f"{ollama_url.rstrip('/')}/api/show",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=2.0) as response:
            body = response.read().decode("utf-8")
    except (urllib_error.URLError, TimeoutError, ValueError):
        return None

    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return None

    raw_capabilities = data.get("capabilities") or data.get("model_info", {}).get("capabilities")
    if isinstance(raw_capabilities, str):
        capabilities = {raw_capabilities.lower()}
    elif isinstance(raw_capabilities, list):
        capabilities = {str(item).lower() for item in raw_capabilities}
    else:
        capabilities = set()

    if not capabilities:
        return None

    base = _infer_capabilities("ollama", model_name)
    return ModelCapabilities(
        supports_tools=("tools" in capabilities) or base.supports_tools,
        supports_json_mode=base.supports_json_mode,
        supports_prefill_assistant=base.supports_prefill_assistant,
        max_output_tokens=base.max_output_tokens,
    )


def resolve_model_config(config: ModelConfig, ollama_url: str = "http://localhost:11434") -> ModelConfig:
    provider = config.provider or infer_provider_from_model_name(config.model_name)
    capabilities = _infer_capabilities(provider, config.model_name)
    family = config.family or infer_family_from_model_name(config.model_name)
    specialization = config.specialization or infer_specialization_from_model_name(config.model_name)
    size_tier = config.size_tier if config.size_tier != "custom" else infer_model_tier(config.model_name)

    if provider == "ollama":
        detected = _detect_ollama_capabilities(config.model_name, ollama_url)
        if detected is not None:
            capabilities = detected

    return replace(
        config,
        provider=provider,
        capabilities=capabilities,
        family=family,
        specialization=specialization,
        size_tier=size_tier,
    )


@dataclass(frozen=True)
class ModelConfig:
    """
    Configuração de um modelo LLM.
    
    Attributes:
        model_name: Nome do modelo (ex: "qwen2.5-coder:14b")
        think: Se deve usar modo "thinking" (para modelos que suportam)
        provider: Provider do modelo ("ollama", "gemini", etc)
        temperature: Temperatura para geração (0.0-1.0)
        num_ctx: Tamanho do contexto
    """
    model_name: str
    think: bool = False
    provider: ProviderType = "ollama"
    temperature: float = 0.1
    num_ctx: int = 32768
    family: str = ""
    specialization: ModelSpecialization = "general"
    size_tier: ModelTier = "custom"
    capabilities: ModelCapabilities = field(
        default_factory=ModelCapabilities
    )
    
    def __str__(self) -> str:
        return f"{self.model_name} ({self.provider})"
    
    def __repr__(self) -> str:
        return f"ModelConfig({self.model_name}, provider={self.provider})"


# ═══════════════════════════════════════════════════════════════════════════
# Categorias de Modelos
# ═══════════════════════════════════════════════════════════════════════════

# ─── SMALL MODELS (7b) ─────────────────────────────────────────────────────
# Mais rápidos, menor consumo de recursos
# Ideais para: testes rápidos, desenvolvimento, CI/CD

SMALL_MODELS: List[ModelConfig] = [
    ModelConfig(
        model_name="qwen2.5-coder:7b",
        think=False,
        family="qwen2.5-coder",
        specialization="coder",
        size_tier="small",
        capabilities=_infer_capabilities("ollama", "qwen2.5-coder:7b"),
    ),
    ModelConfig(
        model_name="codellama:7b",
        think=False,
        family="codellama",
        specialization="coder",
        size_tier="small",
        capabilities=_infer_capabilities("ollama", "codellama:7b"),
    ),
    # ModelConfig(model_name="deepseek-coder:6.7b", think=False),  # Descomentar se disponível
]


# ─── MEDIUM MODELS (14b-16b) ───────────────────────────────────────────────
# Balanceamento entre velocidade e qualidade
# Ideais para: uso geral, avaliações, produção

MEDIUM_MODELS: List[ModelConfig] = [
    ModelConfig(
        model_name="qwen2.5-coder:14b",
        think=False,
        family="qwen2.5-coder",
        specialization="coder",
        size_tier="medium",
        capabilities=_infer_capabilities("ollama", "qwen2.5-coder:14b"),
    ),
    ModelConfig(
        model_name="codellama:13b",
        think=False,
        family="codellama",
        specialization="coder",
        size_tier="medium",
        capabilities=_infer_capabilities("ollama", "codellama:13b"),
    ),
]


# ─── LARGE MODELS (30b+) ───────────────────────────────────────────────────
# Maior qualidade, mais lentos
# Ideais para: casos complexos, benchmarks, referência

LARGE_MODELS: List[ModelConfig] = [
    ModelConfig(
        model_name="qwen2.5-coder:32b",
        think=False,
        family="qwen2.5-coder",
        specialization="coder",
        size_tier="large",
        capabilities=_infer_capabilities("ollama", "qwen2.5-coder:32b"),
    ),
    ModelConfig(
        model_name="codellama:34b",
        think=False,
        family="codellama",
        specialization="coder",
        size_tier="large",
        capabilities=_infer_capabilities("ollama", "codellama:34b"),
    ),
    # ModelConfig(model_name="deepseek-coder:33b", think=False),  # Descomentar se disponível
]


# ─── GEMINI MODELS (Cloud-based) ───────────────────────────────────────────
# Google Gemini - requer API key
# Ideais para: comparação com cloud providers

GEMINI_MODELS: List[ModelConfig] = [
    ModelConfig(
        model_name="gemini-2.5-flash",
        think=False,
        provider="gemini",
        family="gemini",
        specialization="general",
        size_tier="custom",
        capabilities=_infer_capabilities("gemini", "gemini-2.5-flash"),
    ),
    # Adicione outros modelos Gemini aqui conforme necessário
]


# ─── ALL MODELS ────────────────────────────────────────────────────────────
# Lista consolidada do catálogo registrado.
#
# Importante:
# - `ALL_MODELS` representa o registry completo usado por seleção, benchmark
#   por família e negociação de capabilities.
# - Mesmo quando a execução operacional do momento estiver focada em um único
#   provider, o catálogo precisa continuar completo para que as rotas de
#   benchmark/ablação consigam enxergar todas as famílias válidas.

ALL_MODELS: List[ModelConfig] = (
    #SMALL_MODELS + MEDIUM_MODELS + LARGE_MODELS + GEMINI_MODELS
    GEMINI_MODELS
)

_TIER_SORT_ORDER = {
    "small": 0,
    "medium": 1,
    "large": 2,
    "custom": 3,
}


# ═══════════════════════════════════════════════════════════════════════════
# Funções de Seleção
# ═══════════════════════════════════════════════════════════════════════════

def get_models_by_size(size: ModelSize) -> List[ModelConfig]:
    """
    Retorna modelos por categoria de tamanho.
    
    Args:
        size: "small" | "medium" | "large" | "all"
    
    Returns:
        Lista de ModelConfig para a categoria especificada
    
    Examples:
        >>> models = get_models_by_size("small")
        >>> len(models)
        2
        >>> models = get_models_by_size("all")
        >>> len(models) >= 6
        True
    """
    size_map = {
        "small": SMALL_MODELS,
        "medium": MEDIUM_MODELS,
        "large": LARGE_MODELS,
        "all": ALL_MODELS,
    }
    return size_map.get(size, MEDIUM_MODELS)


def get_models_by_family(family: str, size: ModelSize = "all") -> List[ModelConfig]:
    normalized_family = (family or "").strip().lower()
    if not normalized_family:
        return []

    family_models = [
        model for model in ALL_MODELS
        if (model.family or infer_family_from_model_name(model.model_name)).lower() == normalized_family
    ]
    if size != "all":
        family_models = [model for model in family_models if model.size_tier == size]

    return sorted(
        family_models,
        key=lambda model: (
            _TIER_SORT_ORDER.get(model.size_tier, 99),
            model.model_name,
        ),
    )


def get_models_by_provider(provider: ProviderType) -> List[ModelConfig]:
    """
    Retorna modelos de um provider específico.
    
    Args:
        provider: "ollama" | "gemini" | "openai" | "claude"
    
    Returns:
        Lista de ModelConfig do provider especificado
    """
    return [m for m in ALL_MODELS if m.provider == provider]


def get_model_by_name(model_name: str) -> ModelConfig | None:
    """
    Busca um modelo específico pelo nome.
    
    Args:
        model_name: Nome do modelo (ex: "qwen2.5-coder:14b")
    
    Returns:
        ModelConfig se encontrado, None caso contrário
    """
    for model in ALL_MODELS:
        if model.model_name == model_name:
            return model
    return None


def get_default_model() -> ModelConfig:
    """
    Retorna o modelo padrão (qwen2.5-coder:14b).
    
    Returns:
        ModelConfig do modelo padrão
    """
    default = get_model_by_name("qwen2.5-coder:14b")
    return default if default else MEDIUM_MODELS[0]


# ═══════════════════════════════════════════════════════════════════════════
# Estatísticas
# ═══════════════════════════════════════════════════════════════════════════

def get_model_stats() -> dict:
    """
    Retorna estatísticas sobre os modelos configurados.
    
    Returns:
        Dict com contagens e listas por categoria
    """
    return {
        "total_models": len(ALL_MODELS),
        "small_models": len(SMALL_MODELS),
        "medium_models": len(MEDIUM_MODELS),
        "large_models": len(LARGE_MODELS),
        "gemini_models": len(GEMINI_MODELS),
        "models_by_size": {
            "small": [str(m) for m in SMALL_MODELS],
            "medium": [str(m) for m in MEDIUM_MODELS],
            "large": [str(m) for m in LARGE_MODELS],
        },
        "models_by_provider": {
            "ollama": [str(m) for m in get_models_by_provider("ollama")],
            "gemini": [str(m) for m in get_models_by_provider("gemini")],
        },
        "valid_coder_families": get_valid_coder_families(),
    }


def get_models_grouped_by_family() -> Dict[str, List[ModelConfig]]:
    grouped: Dict[str, List[ModelConfig]] = {}
    for model in ALL_MODELS:
        grouped.setdefault(model.family or infer_family_from_model_name(model.model_name), []).append(model)
    return grouped


def get_valid_coder_families() -> Dict[str, Dict[str, str]]:
    """
    Retorna famílias válidas para benchmark homogêneo de coding:
    - todos os modelos da família são specialization='coder'
    - existe ao menos um small, um medium e um large
    """
    valid: Dict[str, Dict[str, str]] = {}
    for family, models in get_models_grouped_by_family().items():
        if not models:
            continue
        if not all(m.specialization == "coder" for m in models):
            continue
        tiers = {m.size_tier: m for m in models if m.size_tier in {"small", "medium", "large"}}
        if {"small", "medium", "large"}.issubset(tiers.keys()):
            valid[family] = {
                "small": tiers["small"].model_name,
                "medium": tiers["medium"].model_name,
                "large": tiers["large"].model_name,
            }
    return valid


def get_models_for_valid_coder_families(
    size: ModelSize = "all",
    families: List[str] | None = None,
) -> List[ModelConfig]:
    valid_families = get_valid_coder_families()
    selected_families = families or sorted(valid_families.keys())
    tier_order = ["small", "medium", "large"] if size == "all" else [size]

    selected_models: List[ModelConfig] = []
    for family in selected_families:
        family_key = (family or "").strip()
        if family_key not in valid_families:
            continue
        for tier in tier_order:
            model_name = valid_families[family_key].get(tier)
            if not model_name:
                continue
            model = get_model_by_name(model_name)
            if model is not None:
                selected_models.append(model)
    return selected_models


def resolve_model_selection(
    *,
    model_name: str | None = None,
    model_size: ModelSize | None = None,
    model_family: str | List[str] | None = None,
    benchmark_valid_coder_families: bool = False,
    family_tier: ModelSize = "all",
    ollama_url: str = "http://localhost:11434",
) -> List[ModelConfig]:
    selections = sum(
        1 for selected in (
            bool(model_name),
            bool(model_size),
            bool(model_family),
            benchmark_valid_coder_families,
        ) if selected
    )
    if selections > 1:
        raise ValueError(
            "Selecione apenas uma entre: model_name, model_size, model_family ou benchmark_valid_coder_families"
        )

    if family_tier != "all" and not (model_family or benchmark_valid_coder_families):
        raise ValueError("family_tier requer model_family ou benchmark_valid_coder_families")

    if model_name:
        model_config = get_model_by_name(model_name)
        if not model_config:
            provider = infer_provider_from_model_name(model_name)
            model_config = ModelConfig(model_name=model_name, provider=provider)
        return [resolve_model_config(model_config, ollama_url=ollama_url)]

    if model_family:
        raw_families = [model_family] if isinstance(model_family, str) else list(model_family)
        normalized_families: List[str] = []
        for item in raw_families:
            for family in (item or "").split(","):
                family = family.strip()
                if family and family not in normalized_families:
                    normalized_families.append(family)

        resolved_models: List[ModelConfig] = []
        missing_families: List[str] = []
        for family in normalized_families:
            family_models = get_models_by_family(family, size=family_tier)
            if not family_models:
                missing_families.append(family)
                continue
            resolved_models.extend(
                resolve_model_config(model, ollama_url=ollama_url)
                for model in family_models
            )
        if missing_families:
            raise ValueError(
                "Família(s) não encontrada(s) ou sem modelos na faixa solicitada: "
                + ", ".join(missing_families)
            )
        return resolved_models

    if benchmark_valid_coder_families:
        models = get_models_for_valid_coder_families(size=family_tier)
        if not models:
            raise ValueError("Nenhuma família coder válida encontrada para benchmark")
        return [resolve_model_config(model, ollama_url=ollama_url) for model in models]

    if model_size:
        return [
            resolve_model_config(model, ollama_url=ollama_url)
            for model in get_models_by_size(model_size)
        ]

    return [resolve_model_config(get_default_model(), ollama_url=ollama_url)]


# ═══════════════════════════════════════════════════════════════════════════
# Helpers para criação de LLM
# ═══════════════════════════════════════════════════════════════════════════

def create_llm(config: ModelConfig, ollama_url: str = "http://localhost:11434"):
    """
    Cria instância de LLM a partir de um ModelConfig.
    
    Args:
        config: Configuração do modelo
        ollama_url: URL do servidor Ollama (apenas para provider="ollama")
    
    Returns:
        Instância do LLM (ChatOllama, ChatGemini ou outro provider)
    
    Raises:
        ValueError: Se o provider não for suportado
        ImportError: Se as dependências do provider não estiverem instaladas
        
    Example:
        >>> # Ollama
        >>> config_ollama = ModelConfig(model_name="qwen2.5-coder:7b", provider="ollama")
        >>> llm_ollama = create_llm(config_ollama)
        >>> 
        >>> # Gemini (requer GEMINI_API_KEY no .env)
        >>> config_gemini = ModelConfig(model_name="gemini-2.5-flash", provider="gemini")
        >>> llm_gemini = create_llm(config_gemini)
    """
    config = resolve_model_config(config, ollama_url=ollama_url)

    if config.provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            raise ImportError(
                "langchain-ollama não instalado. "
                "Execute: pip install langchain-ollama>=0.1.0"
            )
        
        llm = ChatOllama(
            model=config.model_name,
            base_url=ollama_url,
            temperature=config.temperature,
            num_ctx=config.num_ctx,
        )
    
    elif config.provider == "gemini":
        try:
            from src.core.gemini_wrapper import ChatGemini
        except ImportError as e:
            raise ImportError(
                f"Erro ao importar ChatGemini: {e}. "
                "Certifique-se de que google-genai>=1.70.0 está instalado. "
                "Execute: pip install google-genai>=1.70.0"
            )
        
        llm = ChatGemini(
            model=config.model_name,
            temperature=config.temperature,
            max_output_tokens=config.capabilities.max_output_tokens,
        )
    else:
        raise ValueError(
            f"Provider não suportado: {config.provider}. "
            f"Suportados: ollama, gemini"
        )

    # Anexa metadados de execução/capabilities para fallback gracioso nos agentes.
    meta = {
        "model_name": config.model_name,
        "provider": config.provider,
        "temperature": config.temperature,
        "num_ctx": config.num_ctx,
        "capabilities": config.capabilities.to_dict(),
    }
    try:
        setattr(llm, "_brin_capabilities", config.capabilities)
        setattr(llm, "_brin_model_meta", meta)
    except Exception:
        # Alguns wrappers bloqueiam setattr por validação interna.
        object.__setattr__(llm, "_brin_capabilities", config.capabilities)
        object.__setattr__(llm, "_brin_model_meta", meta)
    return llm


# ═══════════════════════════════════════════════════════════════════════════
# Validação
# ═══════════════════════════════════════════════════════════════════════════

def validate_models() -> bool:
    """
    Valida se todos os modelos estão corretamente configurados.
    
    Returns:
        True se válido, False caso contrário
    """
    if not ALL_MODELS:
        return False
    
    # Verifica duplicatas
    names = [m.model_name for m in ALL_MODELS]
    if len(names) != len(set(names)):
        return False
    
    # Verifica se modelo padrão existe
    if not get_default_model():
        return False
    
    return True


# Valida ao importar
assert validate_models(), "Configuração de modelos inválida!"

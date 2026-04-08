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

from dataclasses import dataclass
from typing import List, Literal


# ═══════════════════════════════════════════════════════════════════════════
# Types
# ═══════════════════════════════════════════════════════════════════════════

ProviderType = Literal["ollama", "gemini", "openai", "claude"]
ModelSize = Literal["small", "medium", "large", "all"]


# ═══════════════════════════════════════════════════════════════════════════
# ModelConfig
# ═══════════════════════════════════════════════════════════════════════════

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
    ModelConfig(model_name="qwen2.5-coder:7b", think=False),
    ModelConfig(model_name="codellama:7b", think=False),
    # ModelConfig(model_name="deepseek-coder:6.7b", think=False),  # Descomentar se disponível
]


# ─── MEDIUM MODELS (14b-16b) ───────────────────────────────────────────────
# Balanceamento entre velocidade e qualidade
# Ideais para: uso geral, avaliações, produção

MEDIUM_MODELS: List[ModelConfig] = [
    ModelConfig(model_name="qwen2.5-coder:14b", think=False),
    ModelConfig(model_name="codellama:13b", think=False),
]


# ─── LARGE MODELS (30b+) ───────────────────────────────────────────────────
# Maior qualidade, mais lentos
# Ideais para: casos complexos, benchmarks, referência

LARGE_MODELS: List[ModelConfig] = [
    ModelConfig(model_name="qwen2.5-coder:32b", think=False),
    ModelConfig(model_name="codellama:34b", think=False),
    # ModelConfig(model_name="deepseek-coder:33b", think=False),  # Descomentar se disponível
]


# ─── GEMINI MODELS (Cloud-based) ───────────────────────────────────────────
# Google Gemini - requer API key
# Ideais para: comparação com cloud providers

GEMINI_MODELS: List[ModelConfig] = [
    ModelConfig(model_name="gemini-2.5-flash", think=False, provider="gemini"),
    # Adicione outros modelos Gemini aqui conforme necessário
]


# ─── ALL MODELS ────────────────────────────────────────────────────────────
# Lista consolidada de todos os modelos

ALL_MODELS: List[ModelConfig] = (
    SMALL_MODELS + MEDIUM_MODELS
    #SMALL_MODELS + MEDIUM_MODELS + LARGE_MODELS + GEMINI_MODELS
    #GEMINI_MODELS
)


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
    }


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
    if config.provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            raise ImportError(
                "langchain-ollama não instalado. "
                "Execute: pip install langchain-ollama>=0.1.0"
            )
        
        return ChatOllama(
            model=config.model_name,
            base_url=ollama_url,
            temperature=config.temperature,
            num_ctx=config.num_ctx,
        )
    
    elif config.provider == "gemini":
        try:
            from core.gemini_wrapper import ChatGemini
        except ImportError as e:
            raise ImportError(
                f"Erro ao importar ChatGemini: {e}. "
                "Certifique-se de que google-genai>=1.70.0 está instalado. "
                "Execute: pip install google-genai>=1.70.0"
            )
        
        return ChatGemini(
            model=config.model_name,
            temperature=config.temperature,
            max_output_tokens=2048,  # Limite padrão
        )
    
    else:
        raise ValueError(
            f"Provider não suportado: {config.provider}. "
            f"Suportados: ollama, gemini"
        )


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

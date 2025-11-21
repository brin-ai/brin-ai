"""Configuração centralizada do BDD Agent."""
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field


class OllamaConfig(BaseModel):
    """Configuração do Ollama para LLM e embeddings."""
    base_url: str = "http://localhost:11434"
    default_model: str = "mistral"
    embedding_model: str = "nomic-embed-text"
    temperature: float = 0.7
    max_tokens: int = 4096


class RedisConfig(BaseModel):
    """Configuração do Redis com database isolado."""
    url: str = "redis://localhost:6379"
    indexes: Dict[str, str] = Field(default_factory=lambda: {
        "dataset": "bdd_dataset",
        "project": "bdd_project_{id}",
        "docs": "cucumber_docs",
    })
    embedding_dim: int = 768
    distance_metric: str = "COSINE"


class CucumberConfig(BaseModel):
    """Configuração do Cucumber/Gherkin."""
    features_dir: str = "features"
    steps_dir: str = "features/steps"


class LoggingConfig(BaseModel):
    """Configuração de logging."""
    level: str = "INFO"
    file: Optional[str] = "brin_ai.log"


class MCPConfig(BaseModel):
    """Configuração do MCP."""
    transport: str = "stdio"
    tools: list[str] = Field(default_factory=list)
    indexing: Dict[str, Any] = Field(default_factory=dict)


class Config(BaseModel):
    """Configuração principal do BDD Agent."""
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    cucumber: CucumberConfig = Field(default_factory=CucumberConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)

    @classmethod
    def load(cls, path: str = "config.yaml") -> "Config":
        """Carrega config do YAML."""
        config_path = Path(path)
        if not config_path.exists():
            return cls()

        with open(config_path) as f:
            data = yaml.safe_load(f) or {}

        return cls(**data)


# Singleton global
_config: Optional[Config] = None


def get_config(path: Optional[str] = None) -> Config:
    """Retorna config global (singleton)."""
    global _config
    if _config is None:
        _config = Config.load(path or "config.yaml")
    return _config


def reset_config():
    """Reseta o singleton (útil para testes)."""
    global _config
    _config = None

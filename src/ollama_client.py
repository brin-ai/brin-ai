"""Cliente Ollama único para LLM e embeddings."""
from langchain_ollama import ChatOllama, OllamaEmbeddings
import numpy as np
from typing import List, Optional

from src.config import get_config


class OllamaClient:
    """Cliente Ollama centralizado."""
    
    def __init__(self):
        config = get_config()
        self.config = config.ollama
        self._llm_cache: dict = {}
        self._embeddings: Optional[OllamaEmbeddings] = None
    
    def get_llm(self, model: Optional[str] = None) -> ChatOllama:
        """Retorna LLM (com cache)."""
        model = model or self.config.default_model
        
        if model not in self._llm_cache:
            self._llm_cache[model] = ChatOllama(
                base_url=self.config.base_url,
                model=model,
                temperature=self.config.temperature,
                num_ctx=self.config.max_tokens,
            )
        
        return self._llm_cache[model]
    
    def get_embeddings(self) -> OllamaEmbeddings:
        """Retorna embeddings (singleton)."""
        if self._embeddings is None:
            self._embeddings = OllamaEmbeddings(
                base_url=self.config.base_url,
                model=self.config.embedding_model,
            )
        return self._embeddings
    
    def embed_documents(self, texts: List[str]) -> List[np.ndarray]:
        """Gera embeddings de múltiplos textos."""
        embeddings = self.get_embeddings().embed_documents(texts)
        return [np.array(emb) for emb in embeddings]
    
    def embed_query(self, text: str) -> np.ndarray:
        """Gera embedding de uma query."""
        embedding = self.get_embeddings().embed_query(text)
        return np.array(embedding)


# Singleton
_ollama_client: Optional[OllamaClient] = None


def get_ollama_client() -> OllamaClient:
    """Retorna cliente Ollama (singleton)."""
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = OllamaClient()
    return _ollama_client
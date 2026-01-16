"""Cliente Ollama único para LLM e embeddings."""
from langchain_ollama import ChatOllama, OllamaEmbeddings
import numpy as np
from typing import List, Optional


class OllamaClient:  
    """Cliente Ollama centralizado."""
    
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        default_model: str = "qwen2.5-coder: 14b",  # ✅ Remover espaço
        embedding_model: str = "nomic-embed-text",
        temperature: float = 0.1,
        max_tokens: int = 8192
    ):
        self.base_url = base_url
        self.default_model = default_model
        self.embedding_model = embedding_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._llm_cache:  dict = {}
        self._embeddings: Optional[OllamaEmbeddings] = None
    
    def get_llm(self, model: Optional[str] = None) -> ChatOllama:
        """Retorna LLM (com cache)."""
        model = model or self.default_model
        
        # ✅ Remove espaços do nome do modelo
        model = model. replace(" ", "")
        
        if model not in self._llm_cache:
            self._llm_cache[model] = ChatOllama(
                base_url=self.base_url,
                model=model,  # ✅ Agora sem espaços
                temperature=self.temperature,
                num_ctx=self.max_tokens,
            )
        
        return self._llm_cache[model]
    
    def get_embeddings(self) -> OllamaEmbeddings:
        """Retorna embeddings (singleton)."""
        if self._embeddings is None:
            self._embeddings = OllamaEmbeddings(
                base_url=self.base_url,
                model=self.embedding_model,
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
    
    def test_connection(self) -> bool:
        """Testa conexão com Ollama."""
        try:
            llm = self.get_llm()
            # ✅ Teste simples com mensagem
            result = llm.invoke("Say 'ok'")
            print(f"✅ Teste de conexão: {result. content if hasattr(result, 'content') else result}")
            return True
        except Exception as e:
            print(f"❌ Erro ao conectar com Ollama: {e}")
            return False


# Singleton
_ollama_client:  Optional[OllamaClient] = None


def get_ollama_client() -> OllamaClient:
    """Retorna cliente Ollama (singleton)."""
    global _ollama_client
    if _ollama_client is None: 
        _ollama_client = OllamaClient()
    return _ollama_client
"""
Embedding Generator usando sentence-transformers.

Baseado em:
- Reimers & Gurevych (2019) - "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"
- all-MiniLM-L6-v2: Modelo eficiente (384 dims, 80MB, rápido)
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np

from src.utils.logger import log


class EmbeddingGenerator:
    """
    Gera embeddings para chunks de código usando sentence-transformers.
    
    Modelo: all-MiniLM-L6-v2
    - Dimensões: 384
    - Tamanho: ~80MB
    - Velocidade: ~14000 sentences/sec (GPU), ~2800 sentences/sec (CPU)
    - MTEB Score: 56.26
    
    Referências:
    - https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
    - https://www.sbert.net/
    """
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        batch_size: int = 32,
    ):
        """
        Args:
            model_name: Nome do modelo sentence-transformers
            device: Device para computação ('cpu', 'cuda', None=auto)
            batch_size: Tamanho do batch para encoding
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.model = None
        self._embedding_dim = None
    
    def _load_model(self):
        """Carrega modelo lazy (apenas quando necessário)."""
        if self.model is not None:
            return
        
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers não instalado. "
                "Execute: pip install sentence-transformers"
            )
        
        log.info(f"🔮 Carregando modelo de embeddings: {self.model_name}")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self._embedding_dim = self.model.get_sentence_embedding_dimension()
        log.info(f"   Dimensões: {self._embedding_dim}")
        log.info(f"   Device: {self.model.device}")
    
    def encode(
        self,
        texts: List[str],
        show_progress: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Gera embeddings para lista de textos.
        
        Args:
            texts: Lista de textos a codificar
            show_progress: Mostrar barra de progresso
            normalize: Normalizar embeddings (para cosine similarity)
            
        Returns:
            Array numpy (n_texts, embedding_dim)
        """
        self._load_model()
        
        if not texts:
            return np.array([])
        
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        
        return embeddings.astype(np.float32)
    
    def encode_single(self, text: str, normalize: bool = True) -> np.ndarray:
        """
        Gera embedding para um único texto.
        
        Args:
            text: Texto a codificar
            normalize: Normalizar embedding
            
        Returns:
            Array numpy (embedding_dim,)
        """
        embeddings = self.encode([text], show_progress=False, normalize=normalize)
        return embeddings[0]
    
    @property
    def embedding_dimension(self) -> int:
        """Retorna dimensão dos embeddings."""
        if self._embedding_dim is None:
            self._load_model()
        return self._embedding_dim


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Calcula similaridade cosseno entre dois vetores.
    
    Args:
        a: Vetor 1 (pode estar normalizado)
        b: Vetor 2 (pode estar normalizado)
        
    Returns:
        Similaridade cosseno [-1, 1]
    """
    # Se já normalizados, apenas dot product
    dot = np.dot(a, b)
    
    # Se não normalizados, divide pelas normas
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    
    # Se muito próximo de 1, assume normalizado
    if abs(norm_a - 1.0) < 0.01 and abs(norm_b - 1.0) < 0.01:
        return float(dot)
    
    return float(dot / (norm_a * norm_b))


def batch_cosine_similarity(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """
    Calcula similaridade cosseno entre query e múltiplos candidatos.
    
    Args:
        query: Vetor query (embedding_dim,)
        candidates: Matriz de candidatos (n_candidates, embedding_dim)
        
    Returns:
        Array de similaridades (n_candidates,)
    """
    # Se normalizados, apenas dot product
    similarities = np.dot(candidates, query)
    
    # Se não normalizados
    norm_query = np.linalg.norm(query)
    if abs(norm_query - 1.0) > 0.01:
        # Não normalizado
        norm_candidates = np.linalg.norm(candidates, axis=1)
        similarities = similarities / (norm_candidates * norm_query)
    
    return similarities

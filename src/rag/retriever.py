"""
RAG Retriever - Sistema de recuperação inteligente.

Combina:
- Semantic search com vector similarity
- Filtros por linguagem
- Re-ranking opcional
"""

from __future__ import annotations

from typing import List, Optional

from src.rag.rag_system import CodeChunk, RetrievalResult
from src.rag.embeddings import EmbeddingGenerator
from src.rag.vector_store import RedisVectorStore
from src.utils.logger import log


class RAGRetriever:
    """
    Retriever para busca semântica de chunks de código.
    
    Características:
    - Busca vetorial eficiente
    - Filtros por linguagem automáticos
    - Top-k retrieval configurável
    """
    
    def __init__(
        self,
        vector_store: RedisVectorStore,
        embedding_generator: EmbeddingGenerator,
        default_top_k: int = 5,
    ):
        """
        Args:
            vector_store: Vector store (Redis)
            embedding_generator: Gerador de embeddings
            default_top_k: Número padrão de resultados
        """
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.default_top_k = default_top_k
    
    def retrieve(
        self,
        query: str,
        language: Optional[str] = None,
        chunk_type: Optional[str] = None,
        domain: Optional[str] = None,  # NOVO: Phase 2
        top_k: Optional[int] = None,
    ) -> RetrievalResult:
        """
        Recupera chunks similares à query.
        
        Args:
            query: Query de busca
            language: Filtrar por linguagem
            chunk_type: Filtrar por tipo de chunk
            domain: Filtrar por domain (ui/api/db/cli/general) - Phase 2
            top_k: Número de resultados
            
        Returns:
            RetrievalResult com chunks e scores
        """
        k = top_k if top_k is not None else self.default_top_k
        
        # Gera embedding da query
        query_embedding = self.embedding_generator.encode_single(query)
        
        # Busca no vector store (COM domain filter)
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=k,
            language=language,
            chunk_type=chunk_type,
            domain=domain,  # NOVO: Phase 2
        )
        
        # Separa chunks e scores
        chunks = [chunk for chunk, _ in results]
        scores = [score for _, score in results]
        
        log.debug(f"🔍 RAG Retrieval: {len(chunks)} chunks recuperados")
        if language:
            log.debug(f"   Linguagem: {language}")
        if scores:
            log.debug(f"   Melhor score: {scores[0]:.3f}")
        
        return RetrievalResult(
            chunks=chunks,
            scores=scores,
            query=query,
            total_retrieved=len(chunks),
        )
    
    def retrieve_for_step_generation(
        self,
        feature_content: str,
        language: str,
        top_k: int = 5,
        domain: Optional[str] = None,  # NOVO: Phase 2
    ) -> RetrievalResult:
        """
        Recupera exemplos para geração de step definitions.
        
        Args:
            feature_content: Conteúdo do feature file
            language: Linguagem alvo
            top_k: Número de exemplos
            domain: Domain filter (ui/api/db/cli/general) - Phase 2
            
        Returns:
            RetrievalResult com step definitions similares
        """
        # Prioriza step definitions (COM domain filter se fornecido)
        return self.retrieve(
            query=feature_content,
            language=language,
            chunk_type="step_definition",
            top_k=top_k,
            domain=domain,  # NOVO: Phase 2
        )
    
    def retrieve_for_error_correction(
        self,
        error_message: str,
        current_code: str,
        language: str,
        top_k: int = 3,
    ) -> RetrievalResult:
        """
        Recupera exemplos para correção de erros.
        
        Args:
            error_message: Mensagem de erro
            current_code: Código atual com erro
            language: Linguagem
            top_k: Número de exemplos
            
        Returns:
            RetrievalResult com exemplos de correção
        """
        # Combina erro + código na query
        query = f"{error_message}\n\n{current_code}"
        
        return self.retrieve(
            query=query,
            language=language,
            chunk_type="step_definition",
            top_k=top_k,
        )

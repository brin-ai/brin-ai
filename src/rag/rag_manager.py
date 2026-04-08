"""
RAG Manager - Gerencia o sistema RAG completo.

Responsabilidades:
- Inicializa componentes do RAG
- Gerencia conexão com Redis
- Fornece interface simples para agentes
"""

from __future__ import annotations

from typing import Optional

from src.rag.embeddings import EmbeddingGenerator
from src.rag.vector_store import RedisVectorStore
from src.rag.retriever import RAGRetriever
from src.rag.context_builder import RAGContextBuilder
from src.rag.rag_system import RetrievalResult
from src.utils.logger import log


class RAGManager:
    """
    Gerencia sistema RAG completo.
    
    Uso:
        rag = RAGManager(enabled=True)
        context = rag.get_context_for_step_generation(feature_content, language)
    """
    
    def __init__(
        self,
        enabled: bool = False,
        redis_url: str = "redis://localhost:6379",
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 5,
    ):
        """
        Args:
            enabled: Se RAG está habilitado
            redis_url: URL do Redis
            embedding_model: Modelo de embeddings
            top_k: Número de exemplos a recuperar
        """
        self.enabled = enabled
        self.redis_url = redis_url
        self.embedding_model = embedding_model
        self.top_k = top_k
        
        # Componentes (lazy initialization)
        self._embedding_gen: Optional[EmbeddingGenerator] = None
        self._vector_store: Optional[RedisVectorStore] = None
        self._retriever: Optional[RAGRetriever] = None
        self._context_builder: Optional[RAGContextBuilder] = None
        self._initialized = False
    
    def initialize(self) -> bool:
        """
        Inicializa componentes do RAG.
        
        Returns:
            True se inicializado com sucesso
        """
        if not self.enabled:
            log.info("📚 RAG desabilitado")
            return False
        
        if self._initialized:
            return True
        
        try:
            log.info(f"🚀 Inicializando RAG System...")
            log.info(f"   Redis: {self.redis_url}")
            log.info(f"   Embedding Model: {self.embedding_model}")
            
            # Embedding Generator
            self._embedding_gen = EmbeddingGenerator(
                model_name=self.embedding_model,
                device=None,  # Auto-detect
            )
            
            # Vector Store
            self._vector_store = RedisVectorStore(
                redis_url=self.redis_url,
                embedding_dim=384,  # all-MiniLM-L6-v2
            )
            
            # Verifica se índice existe
            stats = self._vector_store.get_index_stats()
            num_docs = stats.get("num_docs", 0)
            
            if num_docs == 0:
                log.warning("⚠️  RAG index vazio! Execute: python scripts/populate_rag.py")
                return False
            
            log.info(f"   Índice: {num_docs} documentos")
            
            # Retriever
            self._retriever = RAGRetriever(
                vector_store=self._vector_store,
                embedding_generator=self._embedding_gen,
                default_top_k=self.top_k,
            )
            
            # Context Builder
            self._context_builder = RAGContextBuilder(
                max_context_chars=4000,
                max_examples=self.top_k,
            )
            
            self._initialized = True
            log.info("✅ RAG System inicializado")
            
            return True
            
        except Exception as e:
            log.error(f"❌ Erro ao inicializar RAG: {e}")
            self.enabled = False
            return False
    
    def get_context_for_step_generation(
        self,
        feature_content: str,
        language: str,
        steps_to_implement: Optional[List[str]] = None,
        top_k: Optional[int] = None,
    ) -> str:
        """
        Obtém contexto RAG para geração de step definitions.
        
        Args:
            feature_content: Conteúdo do feature file
            language: Linguagem alvo
            steps_to_implement: Lista de steps a implementar (opcional)
            top_k: Número de exemplos a recuperar (opcional, usa self.top_k se None)
            
        Returns:
            String de contexto (vazia se RAG desabilitado ou falhou)
        """
        if not self.enabled or not self._initialized:
            if self.enabled and not self._initialized:
                self.initialize()
            if not self.enabled or not self._initialized:
                return ""
        
        try:
            # Usa top_k fornecido ou padrão
            k = top_k if top_k is not None else self.top_k
            
            # Recupera exemplos similares
            retrieval_result = self._retriever.retrieve_for_step_generation(
                feature_content=feature_content,
                language=language,
                top_k=k,
            )
            
            # Constrói contexto
            context = self._context_builder.build_for_step_generation(
                retrieval_result=retrieval_result,
                feature_content=feature_content,
            )
            
            return context
            
        except Exception as e:
            log.error(f"❌ Erro ao obter contexto RAG: {e}")
            return ""
    
    def get_context_for_correction(
        self,
        current_code: str,
        language: str,
        error_log: Optional[str] = None,
        error_message: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> str:
        """
        Obtém contexto RAG para correção de erros.
        
        Args:
            current_code: Código atual com erro
            language: Linguagem
            error_log: Log de erro completo (opcional)
            error_message: Mensagem de erro específica (opcional, usa error_log se None)
            top_k: Número de exemplos a recuperar (opcional, usa 3 se None)
            
        Returns:
            String de contexto (vazia se RAG desabilitado ou falhou)
        """
        if not self.enabled or not self._initialized:
            return ""
        
        try:
            # Usa error_message ou error_log
            err_msg = error_message or error_log or ""
            
            # Usa top_k fornecido ou padrão (3 para correção)
            k = top_k if top_k is not None else 3
            
            retrieval_result = self._retriever.retrieve_for_error_correction(
                error_message=err_msg,
                current_code=current_code,
                language=language,
                top_k=k,
            )
            
            context = self._context_builder.build_for_error_correction(
                retrieval_result=retrieval_result,
                error_message=err_msg,
            )
            
            return context
            
        except Exception as e:
            log.error(f"❌ Erro ao obter contexto RAG para correção: {e}")
            return ""
    
    def close(self) -> None:
        """Fecha conexões e libera recursos."""
        if self._vector_store:
            self._vector_store.close()
        
        self._initialized = False

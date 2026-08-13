"""
RAG Manager - Gerencia o sistema RAG completo.

Responsabilidades:
- Inicializa componentes do RAG
- Gerencia conexão com Redis
- Fornece interface simples para agentes
"""

from __future__ import annotations

from typing import Any, Optional, List

from src.rag.embeddings import EmbeddingGenerator
from src.rag.vector_store import RedisVectorStore
from src.rag.retriever import RAGRetriever
from src.rag.hybrid_retriever import HybridBDDRetriever  # 🆕 Phase 3
from src.rag.context_builder import RAGContextBuilder
from src.rag.rag_system import RetrievalResult
from src.rag.domain_inference import infer_domain_from_text  # 🆕 Phase 3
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
        self._hybrid_retriever: Optional[HybridBDDRetriever] = None  # 🆕 Phase 3
        self._context_builder: Optional[RAGContextBuilder] = None
        self._initialized = False
        self._last_debug_payload: Optional[dict[str, Any]] = None
    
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
            
            # Retriever (mantém o básico para compatibilidade)
            self._retriever = RAGRetriever(
                vector_store=self._vector_store,
                embedding_generator=self._embedding_gen,
                default_top_k=self.top_k,
            )
            
            # 🆕 Phase 3: Hybrid Retriever (feature-aware + domain filtering)
            self._hybrid_retriever = HybridBDDRetriever(
                vector_store=self._vector_store,
                embedding_generator=self._embedding_gen,
                semantic_weight=0.6,
                keyword_weight=0.3,
                metadata_weight=0.1,
            )
            
            # Context Builder
            self._context_builder = RAGContextBuilder(
                max_context_chars=2600,
                max_examples=2,       # cenários-exemplo (agrupados), não fragmentos soltos
                min_similarity=0.55,  # calibrar no dataset; abaixo disso o RAG vira no-op
            )
            
            self._initialized = True
            log.info("✅ RAG System inicializado (with HybridRetriever)")
            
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
        domain: Optional[str] = None,  # NOVO: Phase 2 - domain filtering
    ) -> str:
        """
        Obtém contexto RAG para geração de step definitions.
        
        Args:
            feature_content: Conteúdo do feature file
            language: Linguagem alvo
            steps_to_implement: Lista de steps a implementar (opcional)
            top_k: Número de exemplos a recuperar (opcional, usa self.top_k se None)
            domain: Domain filter (ui/api/db/cli/general) (opcional, Phase 2)
            
        Returns:
            String de contexto (vazia se RAG desabilitado ou falhou)
        """
        return self.get_context_debug_for_step_generation(
            feature_content=feature_content,
            language=language,
            steps_to_implement=steps_to_implement,
            top_k=top_k,
            domain=domain,
        )["agent_context"]

    def get_context_debug_for_step_generation(
        self,
        feature_content: str,
        language: str,
        steps_to_implement: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        domain: Optional[str] = None,
    ) -> dict[str, Any]:
        """Obtém contexto RAG para geração e preserva query, scores e chunks."""
        payload = self._new_debug_payload(
            agent_name="UnifiedStepsAgent",
            purpose="step_generation",
            request={
                "feature_content": feature_content,
                "steps_to_implement": list(steps_to_implement or []),
                "language": language,
                "top_k": top_k,
                "domain": domain,
                "retriever": "feature_aware_hybrid",
            },
        )
        if not self.enabled or not self._initialized:
            if self.enabled and not self._initialized:
                self.initialize()
            if not self.enabled or not self._initialized:
                payload["enabled"] = False
                payload["status"] = "disabled_or_not_initialized"
                self._last_debug_payload = payload
                return payload
        
        try:
            # Usa top_k fornecido ou padrão
            k = top_k if top_k is not None else self.top_k
            
            # 🆕 Phase 3: Auto-detect domain if not provided
            if domain is None:
                domain = infer_domain_from_text(feature_content)
                log.debug(f"🎯 Auto-detected domain: {domain}")
            payload["request"]["top_k"] = k
            payload["request"]["domain"] = domain
            
            # 🆕 Phase 3: Use HybridRetriever with feature-aware search
            # Over-retrieve: pega mais step defs para o builder reagrupar por (repo,
            # feature) e reconstruir um CENÁRIO completo, em vez de fragmentos soltos.
            retrieval_result = self._hybrid_retriever.retrieve_feature_aware(
                feature_content=feature_content,
                language=language,
                domain=domain,  # Phase 2 + 3: auto-detected or provided
                top_k=max(k, 12),
            )
            
            # Log retrieved chunks info
            if retrieval_result.chunks:
                domains_found = [c.domain for c in retrieval_result.chunks]
                features_found = set(c.feature_name for c in retrieval_result.chunks if c.feature_name)
                log.info(f"🔍 RAG Retrieval: {len(retrieval_result.chunks)} chunks recuperados")
                log.info(f"   Domains: {', '.join(domains_found[:3])}")
                log.info(f"   From {len(features_found)} unique features")
            else:
                log.warning(f"⚠️  RAG returned 0 chunks for domain={domain}, language={language}")
            
            # Constrói contexto e mantém rastreio de scores/chunks usados
            built = self._context_builder.build_for_step_generation_debug(
                retrieval_result=retrieval_result,
                feature_content=feature_content,
                language=language,
            )
            payload.update({
                "status": "ok",
                "retrieval_query": built.get("retrieval_query", ""),
                "total_retrieved": built.get("total_retrieved", 0),
                "retrieved_count": built.get("retrieved_count", 0),
                "retrieved_scores": built.get("retrieved_scores", []),
                "retrieved_examples": built.get("retrieved_examples", []),
                "used_count": built.get("used_count", 0),
                "used_scores": built.get("used_scores", []),
                "used_examples": built.get("used_examples", []),
                "selection": built.get("selection", {}),
                "assembled_context": built.get("context", ""),
                "assembled_context_chars": built.get("context_chars", 0),
                "agent_context": built.get("context", ""),
                "agent_context_chars": built.get("context_chars", 0),
            })
            self._last_debug_payload = payload
            
            return payload
            
        except Exception as e:
            log.error(f"❌ Erro ao obter contexto RAG: {e}")
            payload["status"] = "error"
            payload["error"] = str(e)
            self._last_debug_payload = payload
            return payload
    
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
        return self.get_context_debug_for_correction(
            current_code=current_code,
            language=language,
            error_log=error_log,
            error_message=error_message,
            top_k=top_k,
        )["agent_context"]

    def get_context_debug_for_correction(
        self,
        current_code: str,
        language: str,
        error_log: Optional[str] = None,
        error_message: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> dict[str, Any]:
        """Obtém contexto RAG para correção e preserva query, scores e chunks."""
        err_msg = error_message or error_log or ""
        payload = self._new_debug_payload(
            agent_name="CorrectionAgent",
            purpose="error_correction",
            request={
                "error_message": err_msg,
                "current_code": current_code,
                "language": language,
                "top_k": top_k,
                "retriever": "semantic",
            },
        )
        if not self.enabled or not self._initialized:
            payload["enabled"] = False
            payload["status"] = "disabled_or_not_initialized"
            self._last_debug_payload = payload
            return payload
        
        try:
            # Usa top_k fornecido ou padrão (3 para correção)
            k = top_k if top_k is not None else 3
            payload["request"]["top_k"] = k
            
            retrieval_result = self._retriever.retrieve_for_error_correction(
                error_message=err_msg,
                current_code=current_code,
                language=language,
                top_k=k,
            )
            
            built = self._context_builder.build_for_error_correction_debug(
                retrieval_result=retrieval_result,
                error_message=err_msg,
                language=language,
            )
            payload.update({
                "status": "ok",
                "retrieval_query": built.get("retrieval_query", ""),
                "total_retrieved": built.get("total_retrieved", 0),
                "retrieved_count": built.get("retrieved_count", 0),
                "retrieved_scores": built.get("retrieved_scores", []),
                "retrieved_examples": built.get("retrieved_examples", []),
                "used_count": built.get("used_count", 0),
                "used_scores": built.get("used_scores", []),
                "used_examples": built.get("used_examples", []),
                "selection": built.get("selection", {}),
                "assembled_context": built.get("context", ""),
                "assembled_context_chars": built.get("context_chars", 0),
                "agent_context": built.get("context", ""),
                "agent_context_chars": built.get("context_chars", 0),
            })
            self._last_debug_payload = payload
            
            return payload
            
        except Exception as e:
            log.error(f"❌ Erro ao obter contexto RAG para correção: {e}")
            payload["status"] = "error"
            payload["error"] = str(e)
            self._last_debug_payload = payload
            return payload

    def get_last_debug_payload(self) -> dict[str, Any]:
        """Retorna o último payload de debug RAG produzido pelo manager."""
        return dict(self._last_debug_payload or {})
    
    def close(self) -> None:
        """Fecha conexões e libera recursos."""
        if self._vector_store:
            self._vector_store.close()
        
        self._initialized = False

    def _new_debug_payload(
        self,
        *,
        agent_name: str,
        purpose: str,
        request: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "status": "pending",
            "agent_name": agent_name,
            "purpose": purpose,
            "embedding_model": self.embedding_model,
            "request": request,
            "retrieval_query": "",
            "total_retrieved": 0,
            "retrieved_count": 0,
            "retrieved_scores": [],
            "retrieved_examples": [],
            "used_count": 0,
            "used_scores": [],
            "used_examples": [],
            "selection": {"mode": "none"},
            "assembled_context": "",
            "assembled_context_chars": 0,
            "agent_context": "",
            "agent_context_chars": 0,
        }

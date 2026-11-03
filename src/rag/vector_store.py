"""
Redis Vector Store para RAG.

Usa Redis Stack com RediSearch para armazenamento e busca vetorial eficiente.

Referências:
- Redis Vector Similarity Search: https://redis.io/docs/stack/search/reference/vectors/
- HNSW Algorithm: Malkov & Yashunin (2018)
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import redis
from redis.commands.search.field import TextField, VectorField, TagField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from src.rag.rag_system import CodeChunk
from src.rag.embeddings import EmbeddingGenerator
from src.utils.logger import log


class RedisVectorStore:
    """
    Vector store usando Redis Stack.
    
    Características:
    - HNSW index para busca rápida (~O(log n))
    - Suporta filtros por linguagem
    - Persistência automática
    - Métricas de distância: cosine, L2, IP
    """
    
    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        index_name: str = "brin_ai_rag_index",
        embedding_dim: int = 384,
        distance_metric: str = "COSINE",
    ):
        """
        Args:
            redis_url: URL do Redis
            index_name: Nome do índice
            embedding_dim: Dimensão dos embeddings
            distance_metric: Métrica de distância (COSINE, L2, IP)
        """
        self.redis_url = redis_url
        self.index_name = index_name
        self.embedding_dim = embedding_dim
        self.distance_metric = distance_metric
        
        # Conecta ao Redis
        self.client = redis.from_url(redis_url, decode_responses=False)
        
        # Testa conexão
        try:
            self.client.ping()
            log.info(f"✅ Conectado ao Redis: {redis_url}")
        except redis.ConnectionError as e:
            log.error(f"❌ Falha ao conectar ao Redis: {e}")
            raise
    
    def create_index(self, recreate: bool = False) -> None:
        """
        Cria índice vetorial no Redis.
        
        Args:
            recreate: Se True, deleta índice existente antes de criar
        """
        from redis.commands.search.field import VectorField, TextField, TagField
        from redis.commands.search.index_definition import IndexDefinition, IndexType
        
        # Verifica se índice já existe
        try:
            self.client.ft(self.index_name).info()
            if recreate:
                log.info(f"🗑️  Deletando índice existente: {self.index_name}")
                self.client.ft(self.index_name).dropindex(delete_documents=True)
            else:
                log.info(f"✅ Índice já existe: {self.index_name}")
                return
        except Exception:
            # Índice não existe, continua para criar
            pass
        
        # Schema do índice
        schema = [
            TextField("content"),
            TagField("language"),
            TagField("chunk_type"),
            TextField("repository"),
            TextField("file_path"),
            
            # 🆕 Feature-aware fields (Phase 1)
            TextField("feature_name"),
            TextField("scenario_name"),
            TextField("feature_text"),  # Para semantic search
            TagField("domain"),  # ui/api/db/cli/general
            
            VectorField(
                "embedding",
                "HNSW",  # Hierarchical Navigable Small World
                {
                    "TYPE": "FLOAT32",
                    "DIM": self.embedding_dim,
                    "DISTANCE_METRIC": self.distance_metric,
                    "INITIAL_CAP": 1000,
                },
            ),
        ]
        
        # Cria índice
        definition = IndexDefinition(
            prefix=["chunk:"],
            index_type=IndexType.HASH,
        )
        
        self.client.ft(self.index_name).create_index(
            fields=schema,
            definition=definition,
        )
        
        log.info(f"✅ Índice criado: {self.index_name}")
        log.info(f"   Dimensão: {self.embedding_dim}")
        log.info(f"   Métrica: {self.distance_metric}")
    
    def add_chunks(self, chunks: List[CodeChunk], show_progress: bool = True) -> int:
        """
        Adiciona chunks ao vector store.
        
        Args:
            chunks: Lista de CodeChunks (com embeddings)
            show_progress: Mostrar progresso
            
        Returns:
            Número de chunks adicionados
        """
        if not chunks:
            return 0
        
        added = 0
        pipe = self.client.pipeline(transaction=False)
        
        for i, chunk in enumerate(chunks):
            if chunk.embedding is None:
                log.warning(f"Chunk {chunk.get_id()} sem embedding, pulando...")
                continue
            
            chunk_id = f"chunk:{chunk.get_id()}"
            
            # Converte embedding para bytes
            embedding_bytes = np.array(chunk.embedding, dtype=np.float32).tobytes()
            
            # Documento no Redis
            doc = {
                "content": chunk.content,
                "language": chunk.language,
                "chunk_type": chunk.chunk_type,
                "repository": chunk.repository,
                "file_path": chunk.file_path,
                "metadata": json.dumps(chunk.metadata),
                "embedding": embedding_bytes,
                
                # 🆕 Feature-aware fields (Phase 1)
                "feature_name": chunk.feature_name or "",
                "scenario_name": chunk.scenario_name or "",
                "feature_text": chunk.feature_text or "",
                "domain": chunk.domain or "general",
            }
            
            pipe.hset(chunk_id, mapping=doc)
            added += 1
            
            # Executa batch a cada 100 chunks
            if (i + 1) % 100 == 0:
                pipe.execute()
                pipe = self.client.pipeline(transaction=False)
                if show_progress:
                    log.info(f"   Processados: {i+1}/{len(chunks)} chunks")
        
        # Executa batch final
        if added % 100 != 0:
            pipe.execute()
        
        log.info(f"✅ {added} chunks adicionados ao Redis")
        return added
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        language: Optional[str] = None,
        chunk_type: Optional[str] = None,
        domain: Optional[str] = None,  # NOVO: Phase 2
    ) -> List[Tuple[CodeChunk, float]]:
        """
        Busca chunks similares usando vector search.
        
        Args:
            query_embedding: Embedding da query
            top_k: Número de resultados
            language: Filtrar por linguagem (opcional)
            chunk_type: Filtrar por tipo de chunk (opcional)
            domain: Filtrar por domain (ui/api/db/cli/general) - Phase 2
            
        Returns:
            Lista de (CodeChunk, score) ordenada por score desc
        """
        # Converte embedding para bytes
        query_bytes = np.array(query_embedding, dtype=np.float32).tobytes()
        
        # Constrói query para KNN com filtros
        # Sintaxe RediSearch: (filtros)=>[KNN ...]
        # TAG filter syntax: @field:{value}
        
        filter_parts = []
        if language:
            filter_parts.append(f"@language:{{{language}}}")
        else:
            # Sem filtro de linguagem TODAS as linguagens ficam elegíveis (risco de
            # contaminação cross-linguagem). Não deve acontecer em produção — logamos
            # para não passar silencioso. A defesa final é no context_builder.
            log.warning(
                "RAG search sem filtro de linguagem (language vazio) — "
                "resultados podem misturar linguagens"
            )
        if chunk_type:
            # Omitir chunk_type por ora (todos são step_definition)
            pass
        if domain:  # NOVO: Phase 2 - filtro por domain
            filter_parts.append(f"@domain:{{{domain}}}")
        
        # Monta query final
        if filter_parts:
            # Usa parênteses para agrupar filtros
            filter_str = " ".join(filter_parts)
            base_query = f"({filter_str})=>[KNN {top_k} @embedding $embedding AS score]"
        else:
            base_query = f"*=>[KNN {top_k} @embedding $embedding AS score]"
        
        # Cria query
        query = (
            Query(base_query)
            .return_fields(
                "content", "language", "chunk_type", "repository", "file_path",
                "feature_name", "scenario_name", "feature_text", "domain",  # 🆕
                "metadata", "score"
            )
            .sort_by("score")
            .paging(0, top_k)
            .dialect(2)
        )
        
        # Executa busca
        params = {"embedding": query_bytes}
        results = self.client.ft(self.index_name).search(query, query_params=params)
        
        # Processa resultados
        chunks_and_scores = []
        
        for doc in results.docs:
            # Helper para decodificar campos
            def decode(field):
                if isinstance(field, str):
                    return field
                elif isinstance(field, bytes):
                    return field.decode('utf-8')
                return ""
            
            chunk = CodeChunk(
                content=decode(doc.content),
                language=decode(doc.language),
                chunk_type=decode(doc.chunk_type),
                repository=decode(doc.repository),
                file_path=decode(doc.file_path),
                # 🆕 Feature-aware fields
                feature_name=decode(getattr(doc, 'feature_name', '')),
                scenario_name=decode(getattr(doc, 'scenario_name', '')),
                feature_text=decode(getattr(doc, 'feature_text', '')),
                domain=decode(getattr(doc, 'domain', 'general')),
                metadata=json.loads(decode(doc.metadata)),
            )
            
            # Score (1 - distância normalizada para cosine)
            score = 1 - float(doc.score)
            
            chunks_and_scores.append((chunk, score))
        
        return chunks_and_scores
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do índice."""
        try:
            info = self.client.ft(self.index_name).info()
            
            # Extrai métricas relevantes
            stats = {
                "index_name": self.index_name,
                "num_docs": info.get("num_docs", 0),
                "num_terms": info.get("num_terms", 0),
                "index_size_mb": info.get("inverted_sz_mb", 0),
            }
            
            return stats
        except Exception as e:
            log.error(f"Erro ao obter stats: {e}")
            return {}
    
    def count(self) -> int:
        """Retorna número total de chunks no vector store."""
        try:
            stats = self.get_index_stats()
            return stats.get("num_docs", 0)
        except Exception as e:
            log.error(f"Erro ao contar chunks: {e}")
            return 0
    
    def clear(self) -> None:
        """Limpa todos os chunks do índice."""
        try:
            self.client.ft(self.index_name).dropindex(delete_documents=True)
            log.info(f"✅ Índice limpo: {self.index_name}")
        except Exception as e:
            log.error(f"Erro ao limpar índice: {e}")
    
    def close(self) -> None:
        """Fecha conexão com Redis."""
        if self.client:
            self.client.close()

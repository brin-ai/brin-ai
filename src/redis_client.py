"""Cliente Redis único para todo o sistema com database isolado."""
import redis
import numpy as np
import hashlib
import json
from typing import List, Dict, Any, Optional
from redis.commands.search.field import VectorField, TextField, TagField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from src.config import get_config


class RedisClient:
    """
    Cliente Redis único com suporte a múltiplos índices.
    
    Usa um database dedicado para isolar dados do app de outros serviços Redis.
    """
    
    # Database dedicado para este app (0-15 disponíveis no Redis)
    # Se não especificado na URL, usa database 5 para isolamento
    DEFAULT_DATABASE = 0
    APP_KEY_PREFIX = "brin_ai"  # Prefixo adicional para todas as chaves
    
    def __init__(self, database: Optional[int] = None):
        config = get_config()
        self.config = config.redis
        
        # Determina qual database usar (prioridade: param > url > default)
        self.database = database if database is not None else self._get_database_from_config()
        
        # Cria conexão com database específico
        self.client = self._create_client()
        self._indexes_created = set()
    
    def log_connection_info(self):
        """Loga informações da conexão (chame após inicialização se quiser ver)."""
        print(f"🔌 Redis conectado: database={self.database}, prefix={self.APP_KEY_PREFIX}")
    
    def _get_database_from_config(self) -> int:
        """Obtém database do config ou usa padrão."""
        url = getattr(self.config, 'url', '') or ''
        
        # Tenta extrair database da URL (redis://host:port/db)
        if url:
            # Remove trailing slash e split
            clean_url = url.rstrip('/')
            parts = clean_url.split('/')
            # URL com db: redis://localhost:6379 -> ['redis:', '', 'localhost:6379']
            if len(parts) >= 4 and parts[-1].isdigit():
                return int(parts[-1])
        
        # Tenta do config direto (caso tenha campo database separado)
        if hasattr(self.config, 'database') and self.config.database is not None:
            return self.config.database
        
        # Default: database 5 para isolamento
        return self.DEFAULT_DATABASE
    
    def _create_client(self) -> redis.Redis:
        """Cria cliente Redis com database isolado."""
        url = getattr(self.config, 'url', '') or ''
        
        if url:
            # Verifica se URL já tem database especificado
            clean_url = url.rstrip('/')
            parts = clean_url.split('/')
            has_db_in_url = len(parts) >= 4 and parts[-1].isdigit()
            
            if has_db_in_url:
                # URL já tem database, usa direto
                return redis.from_url(url, decode_responses=False)
            else:
                # Adiciona database à URL
                full_url = f"{clean_url}/{self.database}"
                return redis.from_url(full_url, decode_responses=False)
        
        # Conexão direta sem URL
        return redis.Redis(
            host=getattr(self.config, 'host', 'localhost'),
            port=getattr(self.config, 'port', 6379),
            db=self.database,
            password=getattr(self.config, 'password', None),
            decode_responses=False
        )
    
    def _make_key(self, index_name: str, doc_id: str = "") -> str:
        """
        Cria chave com prefixo do app para isolamento.
        
        Formato: brin_ai:{index_name}:{doc_id}
        """
        if doc_id:
            return f"{self.APP_KEY_PREFIX}:{index_name}:{doc_id}"
        return f"{self.APP_KEY_PREFIX}:{index_name}"
    
    def _get_index_prefix(self, index_name: str) -> str:
        """Retorna prefixo para documentos do índice."""
        return f"{self.APP_KEY_PREFIX}:{index_name}:"
    
    def ensure_index(self, index_name: str, embedding_dim: Optional[int] = None):
        """Cria índice se não existir."""
        full_index_name = self._make_key(index_name)
        
        if full_index_name in self._indexes_created:
            return
        
        try:
            self.client.ft(full_index_name).info()
            self._indexes_created.add(full_index_name)
            return
        except redis.ResponseError:
            pass
        
        # Cria índice
        embedding_dim = embedding_dim or self.config.embedding_dim
        
        schema = (
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": embedding_dim,
                    "DISTANCE_METRIC": self.config.distance_metric,
                }
            ),
            TextField("content"),
            TextField("source"),
            TagField("type"),  # dataset, project, docs
            TextField("metadata"),
        )
        
        definition = IndexDefinition(
            prefix=[self._get_index_prefix(index_name)],
            index_type=IndexType.HASH
        )
        
        self.client.ft(full_index_name).create_index(
            fields=schema,
            definition=definition
        )
        self._indexes_created.add(full_index_name)
        print(f"📦 Índice criado: {full_index_name}")
    
    def add_documents(
        self,
        index_name: str,
        documents: List[Dict[str, Any]],
        embeddings: List[np.ndarray]
    ) -> List[str]:
        """Adiciona documentos a um índice."""
        self.ensure_index(index_name)
        
        doc_ids = []
        with self.client.pipeline() as pipe:
            for doc, emb in zip(documents, embeddings):
                doc_id = self._gen_id(doc)
                key = self._make_key(index_name, doc_id)
                
                pipe.hset(
                    key,
                    mapping={
                        "content": doc["content"],
                        "source": doc.get("source", ""),
                        "type": doc.get("type", ""),
                        "metadata": json.dumps(doc.get("metadata", {})),
                        "embedding": emb.astype(np.float32).tobytes(),
                    }
                )
                doc_ids.append(doc_id)
            
            pipe.execute()
        
        return doc_ids
    
    def search(
        self,
        index_name: str,
        query_embedding: np.ndarray,
        k: int = 5,
        filters: Optional[Dict[str, str]] = None
    ) -> List[Dict[str, Any]]:
        """Busca vetorial."""
        self.ensure_index(index_name)
        
        full_index_name = self._make_key(index_name)
        query_bytes = query_embedding.astype(np.float32).tobytes()
        
        base_query = f"*=>[KNN {k} @embedding $vec AS score]"
        
        if filters:
            filter_str = " ".join(f"@{k}:{{{v}}}" for k, v in filters.items())
            base_query = f"({filter_str})=>[KNN {k} @embedding $vec AS score]"
        
        query = (
            Query(base_query)
            .return_fields("content", "source", "type", "metadata", "score")
            .sort_by("score")
            .dialect(2)
        )
        
        results = self.client.ft(full_index_name).search(
            query,
            query_params={"vec": query_bytes}
        )
        
        return [
            {
                "content": doc.content,
                "source": doc.source,
                "type": doc.type,
                "metadata": json.loads(doc.metadata) if doc.metadata else {},
                "score": float(doc.score),
            }
            for doc in results.docs
        ]
    
    def count(self, index_name: str) -> int:
        """Conta documentos em um índice."""
        full_index_name = self._make_key(index_name)
        try:
            info = self.client.ft(full_index_name).info()
            return int(info.get("num_docs", 0))
        except:
            return 0
    
    def delete_index(self, index_name: str):
        """Deleta um índice e seus documentos."""
        full_index_name = self._make_key(index_name)
        try:
            self.client.ft(full_index_name).dropindex(delete_documents=True)
            self._indexes_created.discard(full_index_name)
            print(f"🗑️  Índice deletado: {full_index_name}")
        except:
            pass
    
    def clear_all_app_data(self):
        """
        Remove TODOS os dados do app (use com cuidado!).
        
        Remove apenas chaves com o prefixo do app, não afeta outros dados.
        """
        pattern = f"{self.APP_KEY_PREFIX}:*"
        cursor = 0
        deleted = 0
        
        while True:
            cursor, keys = self.client.scan(cursor=cursor, match=pattern, count=100)
            if keys:
                self.client.delete(*keys)
                deleted += len(keys)
            if cursor == 0:
                break
        
        self._indexes_created.clear()
        print(f"🧹 Limpeza concluída: {deleted} chaves removidas")
        return deleted
    
    def get_app_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do app no Redis."""
        pattern = f"{self.APP_KEY_PREFIX}:*"
        cursor = 0
        total_keys = 0
        index_counts = {}
        
        while True:
            cursor, keys = self.client.scan(cursor=cursor, match=pattern, count=100)
            total_keys += len(keys)
            
            for key in keys:
                key_str = key.decode() if isinstance(key, bytes) else key
                parts = key_str.split(':')
                if len(parts) >= 2:
                    idx_name = parts[1]
                    index_counts[idx_name] = index_counts.get(idx_name, 0) + 1
            
            if cursor == 0:
                break
        
        return {
            "database": self.database,
            "prefix": self.APP_KEY_PREFIX,
            "total_keys": total_keys,
            "indexes": index_counts,
        }
    
    def _gen_id(self, doc: Dict[str, Any]) -> str:
        """Gera ID único para documento."""
        unique = f"{doc.get('source', '')}:{doc['content'][:100]}"
        return hashlib.md5(unique.encode()).hexdigest()
    
    def ping(self) -> bool:
        """Verifica conexão com Redis."""
        try:
            return self.client.ping()
        except:
            return False


# Singleton
_redis_client: Optional[RedisClient] = None


def get_redis_client(database: Optional[int] = None) -> RedisClient:
    """
    Retorna cliente Redis (singleton).
    
    Args:
        database: Database específico (opcional, ignora se singleton já existe)
    
    Returns:
        Instância do RedisClient
    """
    global _redis_client
    if _redis_client is None:
        _redis_client = RedisClient(database=database)
    return _redis_client


def reset_redis_client():
    """Reseta o singleton (útil para testes)."""
    global _redis_client
    _redis_client = None
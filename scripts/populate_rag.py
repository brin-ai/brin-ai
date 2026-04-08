#!/usr/bin/env python3
"""
Script para popular o sistema RAG com o dataset de step definitions.

Uso:
    python scripts/populate_rag.py
    python scripts/populate_rag.py --dataset data/RAGDataset.jsonl
    python scripts/populate_rag.py --force  # Re-popula mesmo se já existir
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from src.utils.logger import log, setup_logger
from src.rag.rag_system import RAGDatasetLoader
from src.rag.bdd_chunker import BDDStepChunker
from src.rag.embeddings import EmbeddingGenerator
from src.rag.vector_store import RedisVectorStore


def check_redis_connection() -> bool:
    """Verifica se Redis está acessível."""
    try:
        import redis
        client = redis.Redis(host='localhost', port=6379, decode_responses=False)
        client.ping()
        return True
    except Exception as e:
        log.error(f"❌ Redis não está acessível: {e}")
        log.error(f"   Execute: docker-compose up -d")
        return False


def populate_rag(
    dataset_path: str = "data/RAGDataset.jsonl",
    force: bool = False,
) -> bool:
    """
    Popula o vector store com o dataset.
    
    Args:
        dataset_path: Caminho para RAGDataset.jsonl
        force: Se True, re-popula mesmo se já existir
        
    Returns:
        True se sucesso, False caso contrário
    """
    log.info("=" * 70)
    log.info("🔄 Populando sistema RAG")
    log.info("=" * 70)
    
    # 1. Verifica Redis
    log.info("1️⃣  Verificando conexão Redis...")
    if not check_redis_connection():
        return False
    log.info("   ✅ Redis conectado")
    
    # 2. Carrega dataset
    log.info(f"2️⃣  Carregando dataset: {dataset_path}")
    loader = RAGDatasetLoader(dataset_path)
    
    try:
        entries = loader.load()
        log.info(f"   ✅ {len(entries)} entries carregadas")
        stats = loader.get_stats()
        log.info(f"   📊 Por linguagem: {stats['by_language']}")
    except Exception as e:
        log.error(f"   ❌ Erro ao carregar dataset: {e}")
        return False
    
    # 3. Inicializa componentes
    log.info("3️⃣  Inicializando componentes RAG...")
    
    try:
        # Chunker BDD-specific
        log.info("   📦 Usando BDDStepChunker (BDD-specific)")
        chunker = BDDStepChunker()
        
        # Embeddings
        log.info("   🧠 Inicializando EmbeddingGenerator...")
        embedding_gen = EmbeddingGenerator()
        
        # Vector Store
        log.info("   🗄️  Conectando ao Redis Vector Store...")
        vector_store = RedisVectorStore()
        
        log.info("   ✅ Componentes inicializados")
        
    except Exception as e:
        log.error(f"   ❌ Erro ao inicializar componentes: {e}")
        import traceback
        log.error(traceback.format_exc())
        return False
    
    # 4. Processa entries e gera chunks
    log.info("4️⃣  Processando entries e gerando chunks...")
    
    all_chunks = []
    chunk_stats = {
        "total_entries": len(entries),
        "total_chunks": 0,
        "by_language": {},
        "errors": 0,
    }
    
    for idx, entry in enumerate(entries):
        try:
            lang = entry.get("language", "unknown")
            
            # Gera chunks
            chunks = chunker.chunk_entry(entry)
            
            all_chunks.extend(chunks)
            chunk_stats["total_chunks"] += len(chunks)
            chunk_stats["by_language"][lang] = chunk_stats["by_language"].get(lang, 0) + len(chunks)
            
            if (idx + 1) % 100 == 0:
                log.info(f"   Processadas {idx + 1}/{len(entries)} entries ({len(all_chunks)} chunks)")
                
        except Exception as e:
            chunk_stats["errors"] += 1
            log.warning(f"   ⚠️  Erro ao processar entry {idx}: {e}")
            continue
    
    log.info(f"   ✅ {chunk_stats['total_chunks']} chunks gerados de {chunk_stats['total_entries']} entries")
    log.info(f"   📊 Por linguagem: {chunk_stats['by_language']}")
    if chunk_stats["errors"] > 0:
        log.warning(f"   ⚠️  {chunk_stats['errors']} erros durante processamento")
    
    if not all_chunks:
        log.error("   ❌ Nenhum chunk gerado!")
        return False
    
    # 5. Gera embeddings
    log.info("5️⃣  Gerando embeddings...")
    
    try:
        # Extrai textos para embedding
        texts = [chunk.get("searchable_text", chunk.get("content", "")) for chunk in all_chunks]
        
        log.info(f"   🧠 Gerando embeddings para {len(texts)} chunks...")
        embeddings = embedding_gen.encode(texts, show_progress=True)
        log.info(f"   ✅ {len(embeddings)} embeddings gerados (dim: {len(embeddings[0])})")
        
    except Exception as e:
        log.error(f"   ❌ Erro ao gerar embeddings: {e}")
        import traceback
        log.error(traceback.format_exc())
        return False
    
    # 6. Armazena no Redis
    log.info("6️⃣  Armazenando chunks no Redis Vector Store...")
    
    try:
        # Cria índice se não existir
        vector_store.create_index()
        
        # Converte dicts para CodeChunk objects com embeddings
        from src.rag.rag_system import CodeChunk
        
        code_chunks = []
        for chunk_dict, embedding in zip(all_chunks, embeddings):
            code_chunk = CodeChunk(
                content=chunk_dict["content"],
                language=chunk_dict["language"],
                chunk_type=chunk_dict.get("chunk_type", "step_definition"),
                repository=chunk_dict["repository"],
                file_path=chunk_dict.get("source_file", "unknown"),
                # 🆕 Feature-aware fields (Phase 1)
                feature_name=chunk_dict.get("feature_name"),
                scenario_name=chunk_dict.get("scenario_name"),
                feature_text=chunk_dict.get("feature_text"),
                domain=chunk_dict.get("domain", "general"),
                metadata={
                    k: v for k, v in chunk_dict.items()
                    if k not in [
                        "content", "language", "chunk_type", "repository", "source_file",
                        "feature_name", "scenario_name", "feature_text", "domain"
                    ]
                },
                embedding=embedding.tolist(),  # numpy array -> list
            )
            code_chunks.append(code_chunk)
        
        # Adiciona chunks
        added = vector_store.add_chunks(code_chunks)
        log.info(f"   ✅ {added} chunks adicionados ao vector store")
        
    except Exception as e:
        log.error(f"   ❌ Erro ao armazenar chunks: {e}")
        import traceback
        log.error(traceback.format_exc())
        return False
    
    # 7. Verifica
    log.info("7️⃣  Verificando...")
    try:
        final_count = vector_store.count()
        log.info(f"   ✅ Vector store contém {final_count} chunks")
        
        # Teste de busca simples
        test_query = "Given I am logged in as admin"
        log.info(f"   🔍 Teste de busca: '{test_query}'")
        test_embedding = embedding_gen.encode_single(test_query)
        test_results = vector_store.search(test_embedding, top_k=3)
        log.info(f"   ✅ {len(test_results)} resultados retornados")
        if test_results:
            best_chunk, best_score = test_results[0]
            log.info(f"   📊 Melhor match: score={best_score:.3f}")
        
    except Exception as e:
        log.warning(f"   ⚠️  Verificação falhou: {e}")
    
    log.info("=" * 70)
    log.info("✅ RAG populado com sucesso!")
    log.info("=" * 70)
    
    return True


def main():
    parser = argparse.ArgumentParser(description="Popula sistema RAG com dataset")
    parser.add_argument(
        "--dataset", 
        default="data/RAGDataset.jsonl",
        help="Caminho para RAGDataset.jsonl"
    )
    parser.add_argument(
        "--force", 
        action="store_true",
        help="Re-popula mesmo se já existir dados"
    )
    parser.add_argument(
        "--log",
        default=None,
        help="Arquivo de log (default: stdout)"
    )
    
    args = parser.parse_args()
    
    # Setup logger
    if args.log:
        setup_logger(args.log)
    
    # Verifica se dataset existe
    if not Path(args.dataset).exists():
        log.error(f"❌ Dataset não encontrado: {args.dataset}")
        return 1
    
    # Popula
    success = populate_rag(
        dataset_path=args.dataset,
        force=args.force,
    )
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

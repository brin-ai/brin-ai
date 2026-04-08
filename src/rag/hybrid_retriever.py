"""
Hybrid BDD Retriever - Busca híbrida (semantic + keyword) otimizada para BDD.

Combina:
1. Semantic search (embeddings) - captura similaridade conceitual
2. Keyword matching (BM25-like) - captura matches exatos
3. Step type filtering - filtra por Given/When/Then
4. Metadata boosting - aumenta score de chunks relevantes

Baseado em:
- Robertson & Zaragoza (2009) - "The Probabilistic Relevance Framework: BM25 and Beyond"
- Chen et al. (2021) - "Evaluating Large Language Models Trained on Code"
- CodeSearchNet (2019) - Hybrid search outperforms pure neural
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

from src.rag.embeddings import EmbeddingGenerator
from src.rag.rag_system import CodeChunk, RetrievalResult
from src.rag.vector_store import RedisVectorStore
from src.utils.logger import log


class BM25Scorer:
    """
    BM25 scoring para keyword matching.
    
    BM25 é estado-da-arte para keyword-based retrieval.
    Referência: Robertson & Zaragoza (2009)
    """
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Args:
            k1: Term frequency saturation parameter (default: 1.5)
            b: Length normalization parameter (default: 0.75)
        """
        self.k1 = k1
        self.b = b
        self.avg_doc_length = 0
        self.doc_count = 0
        self.doc_lengths: Dict[str, int] = {}
    
    def fit(self, documents: List[Dict]) -> None:
        """
        Pre-calcula estatísticas para BM25.
        
        Args:
            documents: Lista de chunks com 'searchable_text'
        """
        total_length = 0
        for idx, doc in enumerate(documents):
            text = doc.get("searchable_text", doc.get("content", ""))
            length = len(text.split())
            self.doc_lengths[str(idx)] = length
            total_length += length
        
        self.doc_count = len(documents)
        self.avg_doc_length = total_length / max(1, self.doc_count)
    
    def score(
        self, 
        query_terms: List[str], 
        document_text: str,
        doc_id: str,
    ) -> float:
        """
        Calcula BM25 score para documento dado query terms.
        
        Args:
            query_terms: Lista de termos da query
            document_text: Texto do documento
            doc_id: ID do documento (para lookup de length)
            
        Returns:
            BM25 score
        """
        if not query_terms or not document_text:
            return 0.0
        
        doc_terms = document_text.lower().split()
        doc_term_counts = Counter(doc_terms)
        doc_length = self.doc_lengths.get(doc_id, len(doc_terms))
        
        score = 0.0
        
        for term in query_terms:
            term_lower = term.lower()
            
            # Term frequency no documento
            tf = doc_term_counts.get(term_lower, 0)
            
            if tf == 0:
                continue
            
            # IDF approximation (sem corpus completo, usa heurística)
            # Em sistema real, calcularíamos IDF sobre todo o corpus
            idf = 1.0  # Simplified: assume all terms are equally important
            
            # BM25 formula
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (
                1 - self.b + self.b * (doc_length / self.avg_doc_length)
            )
            
            score += idf * (numerator / denominator)
        
        return score


class HybridBDDRetriever:
    """
    Retriever híbrido específico para BDD.
    
    Combina múltiplas estratégias:
    1. Semantic similarity (SBERT embeddings)
    2. Keyword matching (BM25)
    3. Step type filtering (Given/When/Then)
    4. Metadata boosting (interaction type, dependencies)
    
    Estratégia de fusão: Weighted linear combination
    """
    
    def __init__(
        self,
        vector_store: RedisVectorStore,
        embedding_generator: EmbeddingGenerator,
        semantic_weight: float = 0.6,
        keyword_weight: float = 0.3,
        metadata_weight: float = 0.1,
    ):
        """
        Args:
            vector_store: Vector store (Redis)
            embedding_generator: Gerador de embeddings
            semantic_weight: Peso para similaridade semântica (0-1)
            keyword_weight: Peso para keyword matching (0-1)
            metadata_weight: Peso para metadata boosting (0-1)
        """
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        
        # Normaliza weights para somar 1
        total = semantic_weight + keyword_weight + metadata_weight
        self.semantic_weight = semantic_weight / total
        self.keyword_weight = keyword_weight / total
        self.metadata_weight = metadata_weight / total
        
        self.bm25_scorer = BM25Scorer()
        
        log.info(f"🔍 HybridRetriever: semantic={self.semantic_weight:.2f}, "
                 f"keyword={self.keyword_weight:.2f}, metadata={self.metadata_weight:.2f}")
    
    def retrieve(
        self,
        query: str,
        language: str,
        step_type: Optional[str] = None,
        keywords: Optional[List[str]] = None,
        interaction_type: Optional[str] = None,
        domain: Optional[str] = None,  # 🆕 Phase 2: domain filter
        top_k: int = 5,
        over_retrieve_factor: int = 3,
    ) -> RetrievalResult:
        """
        Busca híbrida com múltiplas estratégias.
        
        Args:
            query: Query de busca
            language: Filtrar por linguagem
            step_type: Filtrar por tipo de step (Given/When/Then)
            keywords: Palavras-chave específicas para boost
            interaction_type: Filtrar por tipo de interação (ui/api/db)
            domain: Filtrar por domain (ui/api/db/cli/general) - Phase 2
            top_k: Número de resultados finais
            over_retrieve_factor: Fator de over-retrieval (busca k*factor, depois re-rank)
            
        Returns:
            RetrievalResult com chunks e scores híbridos
        """
        # 1. Semantic search (over-retrieve para permitir re-ranking)
        query_embedding = self.embedding_generator.encode_single(query)
        
        semantic_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k * over_retrieve_factor,
            language=language,
            chunk_type="step_definition",
            domain=domain,  # 🆕 Phase 2: domain filter
        )
        
        if not semantic_results:
            log.warning(f"⚠️  Nenhum resultado semantic para query: {query[:50]}...")
            return RetrievalResult(chunks=[], scores=[], query=query, total_retrieved=0)
        
        log.debug(f"🔍 Semantic search: {len(semantic_results)} chunks recuperados")
        
        # 2. Extrair keywords da query se não fornecidas
        if keywords is None:
            keywords = self._extract_query_keywords(query)
        
        # 3. Calcular scores híbridos
        hybrid_results = []
        
        for chunk, semantic_score in semantic_results:
            # a) Semantic score (já normalizado 0-1)
            sem_score = semantic_score
            
            # b) Keyword score (BM25)
            searchable_text = chunk.metadata.get("searchable_text", chunk.content)
            kw_score = self.bm25_scorer.score(
                query_terms=keywords,
                document_text=searchable_text,
                doc_id=chunk.chunk_id,
            )
            # Normalize BM25 (heurística: divide pelo número de keywords)
            kw_score_normalized = min(1.0, kw_score / max(1, len(keywords)))
            
            # c) Metadata boosting
            meta_score = self._calculate_metadata_score(
                chunk=chunk,
                step_type=step_type,
                interaction_type=interaction_type,
            )
            
            # d) Hybrid score (weighted combination)
            hybrid_score = (
                self.semantic_weight * sem_score +
                self.keyword_weight * kw_score_normalized +
                self.metadata_weight * meta_score
            )
            
            hybrid_results.append((chunk, hybrid_score))
        
        # 4. Re-rank por hybrid score
        hybrid_results.sort(key=lambda x: x[1], reverse=True)
        
        # 5. Aplicar filtros pós-retrieval
        filtered_results = self._apply_filters(
            hybrid_results,
            step_type=step_type,
            interaction_type=interaction_type,
        )
        
        # 6. Retornar top-k
        final_results = filtered_results[:top_k]
        
        if final_results:
            log.debug(f"✅ Hybrid retrieval: {len(final_results)} chunks finais")
            log.debug(f"   Melhor score: {final_results[0][1]:.3f}")
            if len(final_results) > 1:
                log.debug(f"   Pior score: {final_results[-1][1]:.3f}")
        
        chunks = [chunk for chunk, _ in final_results]
        scores = [score for _, score in final_results]
        
        return RetrievalResult(
            chunks=chunks,
            scores=scores,
            query=query,
            total_retrieved=len(chunks),
        )
    
    def retrieve_feature_aware(
        self,
        feature_content: str,
        language: str,
        domain: Optional[str] = None,
        top_k: int = 5,
    ) -> RetrievalResult:
        """
        🆕 Phase 3: Feature-Aware Hierarchical Retrieval.
        
        Two-stage retrieval:
        1. Find features similar to the given feature (using feature_text embeddings)
        2. Retrieve steps from those similar features
        
        Based on Izacard & Grave (2021) - "Leveraging Passage Retrieval with Generative Models"
        - Hierarchical retrieval: coarse-grained (features) → fine-grained (steps)
        
        Args:
            feature_content: Full feature file content
            language: Target language filter
            domain: Domain filter (ui/api/db/cli/general)
            top_k: Number of final step chunks to return
            
        Returns:
            RetrievalResult with steps from similar features
        """
        log.debug(f"🎯 Feature-aware retrieval: searching for similar features first...")
        
        # Step 1: Find similar features (using feature_text field)
        # This searches for chunks where feature_text is similar to our feature
        query_embedding = self.embedding_generator.encode_single(feature_content)
        
        # Retrieve more chunks initially (over-retrieval for re-ranking)
        feature_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k * 5,  # Over-retrieve 5x
            language=language,
            chunk_type="step_definition",
            domain=domain,  # Domain filter applied
        )
        
        if not feature_results:
            log.warning(f"⚠️  No features found for domain={domain}, language={language}")
            return RetrievalResult(chunks=[], scores=[], query=feature_content[:100], total_retrieved=0)
        
        log.debug(f"   Found {len(feature_results)} candidates from {len(set(c.feature_name for c,_ in feature_results))} unique features")
        
        # Step 2: Re-rank chunks considering BOTH:
        # - Semantic similarity (already in scores)
        # - Feature-level relevance (boost chunks from same feature)
        
        # Group chunks by feature
        feature_groups: Dict[str, List[Tuple[CodeChunk, float]]] = {}
        for chunk, score in feature_results:
            feat_name = chunk.feature_name or "unknown"
            if feat_name not in feature_groups:
                feature_groups[feat_name] = []
            feature_groups[feat_name].append((chunk, score))
        
        # Calculate feature-level scores (avg score of top chunks per feature)
        feature_scores = {}
        for feat_name, chunks_and_scores in feature_groups.items():
            # Take avg of top 3 chunks from this feature
            top_chunks = sorted(chunks_and_scores, key=lambda x: x[1], reverse=True)[:3]
            avg_score = sum(s for _, s in top_chunks) / len(top_chunks)
            feature_scores[feat_name] = avg_score
        
        # Re-rank: boost chunks from high-scoring features
        reranked_results = []
        for chunk, step_score in feature_results:
            feat_name = chunk.feature_name or "unknown"
            feature_score = feature_scores.get(feat_name, 0.0)
            
            # Combined score: 70% step similarity + 30% feature similarity
            combined_score = 0.7 * step_score + 0.3 * feature_score
            reranked_results.append((chunk, combined_score))
        
        # Sort by combined score
        reranked_results.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k
        final_results = reranked_results[:top_k]
        
        chunks = [chunk for chunk, _ in final_results]
        scores = [score for _, score in final_results]
        
        log.debug(f"   ✅ Returned {len(chunks)} steps from {len(set(c.feature_name for c in chunks))} features")
        if chunks:
            log.debug(f"      Best: {chunks[0].repository} | {chunks[0].feature_name[:40]}... | score={scores[0]:.3f}")
        
        return RetrievalResult(
            chunks=chunks,
            scores=scores,
            query=feature_content[:100] + "...",
            total_retrieved=len(chunks),
        )
    
    def retrieve_for_step_generation(
        self,
        feature_content: str,
        steps_to_implement: List[str],
        language: str,
        top_k_per_step: int = 2,
    ) -> RetrievalResult:
        """
        Recupera exemplos para geração de steps.
        
        Estratégia: Para cada step a implementar, busca 2-3 exemplos similares.
        
        Args:
            feature_content: Conteúdo do feature file
            steps_to_implement: Lista de steps (ex: "Given I am logged in")
            language: Linguagem alvo
            top_k_per_step: Quantos exemplos por step
            
        Returns:
            RetrievalResult agregado (deduplica chunks)
        """
        all_chunks = []
        all_scores = []
        seen_chunk_ids = set()
        
        for step in steps_to_implement:
            # Parse step type e texto
            step_type, step_text = self._parse_step_line(step)
            keywords = self._extract_query_keywords(step_text)
            
            # Busca híbrida
            result = self.retrieve(
                query=step,
                language=language,
                step_type=step_type,
                keywords=keywords,
                top_k=top_k_per_step,
            )
            
            # Adiciona chunks não-duplicados
            for chunk, score in zip(result.chunks, result.scores):
                if chunk.chunk_id not in seen_chunk_ids:
                    all_chunks.append(chunk)
                    all_scores.append(score)
                    seen_chunk_ids.add(chunk.chunk_id)
        
        # Re-ordena por score
        combined = list(zip(all_chunks, all_scores))
        combined.sort(key=lambda x: x[1], reverse=True)
        
        final_chunks = [c for c, _ in combined]
        final_scores = [s for _, s in combined]
        
        log.info(f"📚 Step generation: {len(final_chunks)} exemplos únicos recuperados para {len(steps_to_implement)} steps")
        
        return RetrievalResult(
            chunks=final_chunks,
            scores=final_scores,
            query=f"{len(steps_to_implement)} steps from feature",
            total_retrieved=len(final_chunks),
        )
    
    def retrieve_for_error_correction(
        self,
        error_log: str,
        current_code: str,
        language: str,
        top_k: int = 3,
    ) -> RetrievalResult:
        """
        Recupera exemplos para correção de erros.
        
        Estratégia: Busca por keywords do erro + padrões de código similares.
        
        Args:
            error_log: Log de erro completo
            current_code: Código que falhou
            language: Linguagem
            top_k: Número de exemplos
            
        Returns:
            RetrievalResult com exemplos de correção
        """
        # Extrai keywords do erro
        error_keywords = self._extract_error_keywords(error_log)
        
        # Combina erro + código para query
        query = f"{error_log[-500:]}\n\n{current_code[:500]}"
        
        return self.retrieve(
            query=query,
            language=language,
            keywords=error_keywords,
            top_k=top_k,
        )
    
    def _extract_query_keywords(self, query: str) -> List[str]:
        """
        Extrai keywords importantes da query.
        Remove stop words, mantém verbos/substantivos.
        """
        # Remove Gherkin placeholders
        text = query.lower()
        text = re.sub(r'\{[^}]+\}', '<PARAM>', text)
        text = re.sub(r'["\'].*?["\']', '<STRING>', text)
        
        # Tokeniza
        tokens = re.findall(r'\w+', text)
        
        # Remove stop words
        stop_words = {
            'i', 'a', 'an', 'the', 'is', 'are', 'am', 'be', 'to', 'of', 'in', 'on', 'at',
            'for', 'with', 'by', 'from', 'as', 'that', 'this', 'it', 'has', 'have', 'had',
            'param', 'string',
        }
        
        keywords = [t for t in tokens if t not in stop_words and len(t) > 2]
        
        return keywords
    
    def _extract_error_keywords(self, error_log: str) -> List[str]:
        """Extrai keywords importantes de error logs."""
        # Palavras-chave comuns em erros
        error_patterns = [
            r'undefined\s+(\w+)',
            r'cannot\s+(\w+)',
            r'missing\s+(\w+)',
            r'no\s+such\s+(\w+)',
            r'(\w+)\s+not\s+found',
            r'(\w+Error)',
            r'(\w+Exception)',
        ]
        
        keywords = []
        for pattern in error_patterns:
            matches = re.findall(pattern, error_log, re.IGNORECASE)
            keywords.extend(matches)
        
        return list(set(keywords))  # Deduplica
    
    def _parse_step_line(self, step: str) -> Tuple[str, str]:
        """
        Parse linha de step em (type, text).
        
        Ex: "Given I am logged in" -> ("Given", "I am logged in")
        """
        step = step.strip()
        for step_type in ['Given', 'When', 'Then', 'And', 'But']:
            if step.startswith(step_type):
                text = step[len(step_type):].strip()
                return (step_type, text)
        
        # Fallback: considera tudo como texto
        return ("Given", step)
    
    def _calculate_metadata_score(
        self,
        chunk: CodeChunk,
        step_type: Optional[str],
        interaction_type: Optional[str],
    ) -> float:
        """
        Calcula score baseado em metadados.
        
        Boost para chunks que:
        - Têm mesmo step_type
        - Têm mesmo interaction_type
        - Têm assertion library conhecida
        """
        score = 0.5  # Base score
        
        # Boost por step type match
        if step_type and chunk.metadata.get("step_type") == step_type:
            score += 0.3
        
        # Boost por interaction type match
        if interaction_type and chunk.metadata.get("interaction_type") == interaction_type:
            score += 0.2
        
        # Boost se tem assertion library conhecida
        if chunk.metadata.get("assertion_lib") not in [None, "unknown"]:
            score += 0.1
        
        return min(1.0, score)
    
    def _apply_filters(
        self,
        results: List[Tuple[CodeChunk, float]],
        step_type: Optional[str],
        interaction_type: Optional[str],
    ) -> List[Tuple[CodeChunk, float]]:
        """
        Aplica filtros hard (mantém apenas chunks que passam).
        
        Se filtro é None, não filtra por esse critério.
        """
        filtered = results
        
        # Filtro por step_type (se especificado)
        if step_type:
            filtered = [
                (chunk, score) for chunk, score in filtered
                if chunk.metadata.get("step_type") == step_type
            ]
        
        # Filtro por interaction_type (se especificado)
        if interaction_type:
            filtered = [
                (chunk, score) for chunk, score in filtered
                if chunk.metadata.get("interaction_type") == interaction_type
            ]
        
        return filtered

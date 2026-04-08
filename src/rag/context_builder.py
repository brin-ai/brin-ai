"""
RAG Context Builder - Constrói contexto enriquecido para LLMs.

Formata exemplos recuperados do RAG em contexto útil para os agentes.
"""

from __future__ import annotations

from typing import Optional

from src.rag.rag_system import RetrievalResult
from src.utils.logger import log


class RAGContextBuilder:
    """
    Constrói contexto enriquecido a partir de resultados RAG.
    
    Características:
    - Formatação específica por tipo de agente
    - Controle de tamanho de contexto
    - Templates otimizados para LLMs
    """
    
    def __init__(
        self,
        max_context_chars: int = 4000,
        max_examples: int = 5,
    ):
        """
        Args:
            max_context_chars: Máximo de caracteres no contexto
            max_examples: Máximo de exemplos a incluir
        """
        self.max_context_chars = max_context_chars
        self.max_examples = max_examples
    
    def build_for_step_generation(
        self,
        retrieval_result: Optional[RetrievalResult],
        feature_content: str,
    ) -> str:
        """
        Constrói contexto para geração de step definitions.
        
        Args:
            retrieval_result: Resultados do RAG (ou None se RAG desabilitado)
            feature_content: Conteúdo do feature file
            
        Returns:
            String de contexto para o LLM
        """
        if not retrieval_result or not retrieval_result.chunks:
            return ""  # Sem RAG
        
        context_parts = [
            "# 📚 Exemplos Similares (RAG):\n",
            "# Use estes step definitions como referência para gerar código de alta qualidade.\n",
            "# Observe os padrões, bibliotecas e estruturas usadas.\n\n",
        ]
        
        total_chars = sum(len(p) for p in context_parts)
        examples_added = 0
        
        for i, (chunk, score) in enumerate(retrieval_result.get_top_k(self.max_examples)):
            if total_chars >= self.max_context_chars:
                break
            if examples_added >= self.max_examples:
                break
            
            # Header do exemplo
            example_header = f"\n## Exemplo {i+1} (similaridade: {score:.2f})\n"
            example_header += f"Repositório: {chunk.repository}\n\n"
            
            # Conteúdo
            lang_ext = self._get_file_extension(chunk.language)
            example_content = f"```{lang_ext}\n{chunk.content}\n```\n"
            
            example_str = example_header + example_content
            
            # Verifica se cabe
            if total_chars + len(example_str) > self.max_context_chars:
                break
            
            context_parts.append(example_str)
            total_chars += len(example_str)
            examples_added += 1
        
        if examples_added > 0:
            log.debug(f"   📚 RAG Context: {examples_added} exemplos, {total_chars} chars")
        
        return "".join(context_parts)
    
    def build_for_error_correction(
        self,
        retrieval_result: Optional[RetrievalResult],
        error_message: str,
    ) -> str:
        """
        Constrói contexto para correção de erros.
        
        Args:
            retrieval_result: Resultados do RAG
            error_message: Mensagem de erro
            
        Returns:
            String de contexto para o LLM
        """
        if not retrieval_result or not retrieval_result.chunks:
            return ""  # Sem RAG
        
        context_parts = [
            "# 📚 Exemplos de Código Correto (RAG):\n",
            "# Use estes exemplos como referência para corrigir o erro.\n\n",
        ]
        
        total_chars = sum(len(p) for p in context_parts)
        examples_added = 0
        
        for i, (chunk, score) in enumerate(retrieval_result.get_top_k(3)):  # Menos exemplos para correção
            if total_chars >= self.max_context_chars:
                break
            
            example_header = f"\n## Exemplo {i+1}\n"
            lang_ext = self._get_file_extension(chunk.language)
            example_content = f"```{lang_ext}\n{chunk.content}\n```\n"
            
            example_str = example_header + example_content
            
            if total_chars + len(example_str) > self.max_context_chars:
                break
            
            context_parts.append(example_str)
            total_chars += len(example_str)
            examples_added += 1
        
        return "".join(context_parts)
    
    def build_for_planning(
        self,
        retrieval_result: Optional[RetrievalResult],
        scenario_description: str,
    ) -> str:
        """
        Constrói contexto para planning.
        
        Args:
            retrieval_result: Resultados do RAG
            scenario_description: Descrição do cenário
            
        Returns:
            String de contexto para o LLM
        """
        if not retrieval_result or not retrieval_result.chunks:
            return ""  # Sem RAG
        
        context_parts = [
            "# 📚 Exemplos de Projetos Similares (RAG):\n\n",
        ]
        
        total_chars = sum(len(p) for p in context_parts)
        
        # Para planning, mostra visão geral dos repos similares
        seen_repos = set()
        for chunk, score in retrieval_result.get_top_k(10):
            repo = chunk.repository
            if repo in seen_repos:
                continue
            
            seen_repos.add(repo)
            repo_info = f"- {repo} (similaridade: {score:.2f})\n"
            
            if total_chars + len(repo_info) > 1000:  # Limita info de repos
                break
            
            context_parts.append(repo_info)
            total_chars += len(repo_info)
        
        return "".join(context_parts)
    
    @staticmethod
    def _get_file_extension(language: str) -> str:
        """Mapeia linguagem para extensão."""
        mapping = {
            "ruby": "ruby",
            "nodejs": "typescript",
            "java": "java",
        }
        return mapping.get(language, language)

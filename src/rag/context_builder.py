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
        language: Optional[str] = None,
    ) -> str:
        """
        Constrói contexto para geração de step definitions.

        Cada exemplo é apresentado como PAR (cenário Gherkin ↔ step definition):
        o modelo vê o QUE o step atende (o cenário `.feature`) junto do COMO
        (o código), não só o código solto. Ref. Husain et al. (2019) — "pair
        docstring+code as unit".

        Args:
            retrieval_result: Resultados do RAG (ou None se RAG desabilitado)
            feature_content: Conteúdo do feature file alvo (não usado como exemplo)
            language: Linguagem alvo — filtra exemplos para a MESMA família de
                linguagem (evita injetar Ruby numa geração TS, etc.)

        Returns:
            String de contexto para o LLM
        """
        if not retrieval_result or not retrieval_result.chunks:
            return ""  # Sem RAG

        # Prefere step definitions (o "como"); descarta chunks de outra linguagem.
        pairs = [
            (chunk, score)
            for chunk, score in retrieval_result.get_top_k(max(self.max_examples * 3, self.max_examples))
            if self._language_matches(language, chunk.language)
            and chunk.chunk_type in (None, "", "step_definition")
        ]
        # Fallback: se o filtro por tipo esvaziou, usa qualquer chunk da linguagem certa.
        if not pairs:
            pairs = [
                (chunk, score)
                for chunk, score in retrieval_result.get_top_k(self.max_examples)
                if self._language_matches(language, chunk.language)
            ]
        if not pairs:
            return ""

        context_parts = [
            "# 📚 Exemplos similares recuperados (RAG) — pares (cenário .feature ↔ step definition):\n",
            "# Referência de estilo/bibliotecas/estrutura. NÃO copie os patterns como novas definições.\n\n",
        ]

        total_chars = sum(len(p) for p in context_parts)
        examples_added = 0

        for i, (chunk, score) in enumerate(pairs):
            if total_chars >= self.max_context_chars or examples_added >= self.max_examples:
                break

            example_header = (
                f"\n## Exemplo {examples_added + 1} (similaridade: {score:.2f}) — {chunk.repository}\n"
            )

            # Par: mostra o cenário Gherkin que este step definition atende (quando
            # o índice carrega essa informação — ver SemanticCodeChunker).
            gherkin = self._format_paired_gherkin(chunk)

            lang_ext = self._get_file_extension(chunk.language)
            example_content = f"```{lang_ext}\n{chunk.content}\n```\n"

            example_str = example_header + gherkin + example_content
            if total_chars + len(example_str) > self.max_context_chars:
                break

            context_parts.append(example_str)
            total_chars += len(example_str)
            examples_added += 1

        if examples_added == 0:
            return ""

        log.debug(f"   📚 RAG Context: {examples_added} exemplos, {total_chars} chars")
        return "".join(context_parts)

    @staticmethod
    def _language_matches(target: Optional[str], chunk_language: Optional[str]) -> bool:
        """Compara linguagem alvo e do chunk pela mesma FAMÍLIA (nodejs≈ts≈js)."""
        if not target:
            return True
        family = {
            "typescript": "nodejs",
            "javascript": "nodejs",
            "nodejs": "nodejs",
            "ts": "nodejs",
            "js": "nodejs",
        }
        t = family.get(target.lower(), target.lower())
        c = family.get((chunk_language or "").lower(), (chunk_language or "").lower())
        return t == c

    @staticmethod
    def _format_paired_gherkin(chunk) -> str:
        """Renderiza o cenário .feature pareado com o step definition, se disponível."""
        scenario = getattr(chunk, "scenario_name", None)
        feature_text = getattr(chunk, "feature_text", None)
        if feature_text:
            snippet = feature_text.strip()
            if len(snippet) > 600:
                snippet = snippet[:600].rstrip() + "\n# ..."
            return f"Cenário atendido:\n```gherkin\n{snippet}\n```\n"
        if scenario:
            return f"Cenário atendido: {scenario}\n"
        return ""
    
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

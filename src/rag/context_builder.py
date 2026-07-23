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
        max_context_chars: int = 2600,
        max_examples: int = 2,
        min_similarity: float = 0.55,
        low_confidence_min_similarity: float = 0.30,
    ):
        """
        Args:
            max_context_chars: Máximo de caracteres no contexto
            max_examples: Máximo de CENÁRIOS-exemplo a incluir (1-2 é o ideal)
            min_similarity: Limiar de similaridade. Abaixo dele o RAG não injeta nada
                (no-op) — melhor que empurrar exemplo irrelevante de outro repo, que
                comprovadamente PIORA o resultado (o modelo imita imports/APIs que não
                existem no alvo). Precisa ser calibrado no dataset; logamos os scores.
        """
        self.max_context_chars = max_context_chars
        self.max_examples = max_examples
        self.min_similarity = min_similarity
        # Piso do tier de baixa confiança: entre este valor e min_similarity, injeta UM
        # exemplo rotulado "só estrutura". Abaixo dele, nada.
        self.low_confidence_min_similarity = low_confidence_min_similarity
    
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

        scores = retrieval_result.scores or []
        # 1. Filtro: mesma família de linguagem + step_definition + LIMIAR de relevância.
        #    Sem match forte o suficiente → NÃO injeta nada. Isso evita o modo de falha
        #    observado: exemplos cross-repo de baixa similaridade (0.3-0.5) que o modelo
        #    imita, adotando imports/APIs inexistentes no alvo.
        scored = [
            (chunk, score)
            for chunk, score in zip(retrieval_result.chunks, scores)
            if self._language_matches(language, chunk.language)
            and chunk.chunk_type in (None, "", "step_definition")
            and score >= self.min_similarity
        ]
        if not scored:
            # Tier de BAIXA CONFIANÇA: sem exemplo forte, mas há um "morno"
            # (low_confidence_min_similarity <= score < min_similarity). Injeta UM,
            # explicitamente rotulado como referência-só-de-estrutura, em vez de descartar
            # sinal útil. Abaixo do piso → nada (contexto irrelevante prejudica — cf. Shi
            # et al. 2023). Sinalizar a (baixa) relevância segue RAG reflexivo (Self-RAG).
            low_conf = [
                (chunk, score)
                for chunk, score in zip(retrieval_result.chunks, scores)
                if self._language_matches(language, chunk.language)
                and chunk.chunk_type in (None, "", "step_definition")
                and self.low_confidence_min_similarity <= score < self.min_similarity
            ]
            if low_conf:
                return self._build_low_confidence_block(low_conf)
            best = max(scores) if scores else 0.0
            log.info(
                f"   📚 RAG: nenhum exemplo ≥ limiar {self.min_similarity:.2f} "
                f"(melhor={best:.2f}); contexto RAG vazio (no-op) — evita ruído cross-repo"
            )
            return ""

        # 2. Agrupa por (repo, feature): reconstrói o CENÁRIO do outro projeto (várias
        #    step defs juntas) em vez de fragmentos soltos de repos diferentes.
        groups: dict = {}
        for chunk, score in scored:
            key = (chunk.repository or "?", chunk.feature_name or chunk.scenario_name or "?")
            g = groups.setdefault(key, {"score": 0.0, "chunks": [], "rep": chunk})
            g["score"] = max(g["score"], score)
            g["chunks"].append(chunk)
        ranked = sorted(groups.values(), key=lambda g: g["score"], reverse=True)

        context_parts = [
            "# 📚 Cenário(s) parecido(s) de OUTRO projeto (RAG) — referência de ABORDAGEM:\n",
            "# Aprenda a ESTRUTURA (organização GWT, como reusar World/hooks/helpers, como chamar "
            "HTTP/assert). NÃO copie imports, nomes de helper, rotas nem APIs: os do ALVO vêm do "
            "próprio repo (env/system code/deps abaixo), não deste exemplo.\n\n",
        ]
        total_chars = sum(len(p) for p in context_parts)
        added = 0
        for g in ranked[: self.max_examples]:
            if total_chars >= self.max_context_chars:
                break
            chunk = g["rep"]
            header = f"\n## Projeto {chunk.repository} — similaridade {g['score']:.2f}\n"
            gherkin = self._format_paired_gherkin(chunk)
            code = self._join_group_step_defs(g["chunks"])
            lang_ext = self._get_file_extension(chunk.language)
            block = f"{header}{gherkin}```{lang_ext}\n{code}\n```\n"
            if total_chars + len(block) > self.max_context_chars and added > 0:
                break
            context_parts.append(block)
            total_chars += len(block)
            added += 1

        if added == 0:
            return ""

        log.info(
            f"   📚 RAG Context: {added} cenário(s) de outro projeto, {total_chars} chars "
            f"(limiar={self.min_similarity:.2f})"
        )
        return "".join(context_parts)

    def _build_low_confidence_block(self, low_conf: list) -> str:
        """Um único exemplo 'morno' (abaixo do limiar forte, acima do piso), rotulado
        como referência SÓ de estrutura.

        Base: RAG adaptativo/reflexivo (Self-RAG, Asai et al. 2023) — sinalizar a (baixa)
        relevância ao modelo em vez de corte binário, preservando sinal estrutural sem
        convidar à imitação de imports/APIs (a falha observada com exemplos de baixa sim).
        """
        chunk, score = max(low_conf, key=lambda cs: cs[1])
        header = (
            "# 📚 Exemplo de OUTRO projeto — ⚠️ BAIXA CONFIANÇA "
            f"(similaridade {score:.2f}): use SÓ como referência de ESTRUTURA (organização "
            "GWT; como reusar World/hooks/helpers). NÃO copie imports, nomes de helper, "
            "rotas nem APIs — nada concreto; o alvo vem do próprio repo.\n\n"
        )
        gherkin = self._format_paired_gherkin(chunk)
        code = self._join_group_step_defs([chunk])
        lang_ext = self._get_file_extension(chunk.language)
        block = f"{header}{gherkin}```{lang_ext}\n{code}\n```\n"
        if len(block) > self.max_context_chars:
            block = block[: self.max_context_chars].rstrip() + "\n"
        log.info(
            f"   📚 RAG: exemplo de BAIXA CONFIANÇA (sim {score:.2f}) incluído "
            "como referência estrutural"
        )
        return block

    def _join_group_step_defs(self, chunks, max_chars: int = 1800) -> str:
        """Junta as step defs de um mesmo cenário-fonte (dedup + cap de tamanho)."""
        seen, parts = set(), []
        for c in chunks:
            code = (getattr(c, "content", "") or "").strip()
            if not code or code in seen:
                continue
            seen.add(code)
            parts.append(code)
        joined = "\n\n".join(parts)
        if len(joined) > max_chars:
            joined = joined[:max_chars].rstrip() + "\n# ... (exemplo truncado)"
        return joined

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
        language: Optional[str] = None,
    ) -> str:
        """
        Constrói contexto para correção de erros.

        Args:
            retrieval_result: Resultados do RAG
            error_message: Mensagem de erro
            language: Linguagem alvo — filtra exemplos para a MESMA família (defesa em
                profundidade contra contaminação cross-linguagem no caminho de correção)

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
            # Defesa em profundidade: nunca injetar exemplo de OUTRA família de linguagem
            # (paridade com build_for_step_generation). O filtro por TAG no vector store é
            # a 1ª linha; aqui garantimos que um alvo Ruby jamais receba exemplo JS mesmo
            # que o filtro upstream falhe (ex.: language vazio → filtro omitido).
            if not self._language_matches(language, getattr(chunk, "language", None)):
                continue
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

        if examples_added == 0:
            return ""  # nada da MESMA linguagem sobreviveu — não injeta cabeçalho órfão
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

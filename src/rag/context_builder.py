"""
RAG Context Builder - Constrói contexto enriquecido para LLMs.

Formata exemplos recuperados do RAG em contexto útil para os agentes.
"""

from __future__ import annotations

import json
from typing import Any, Optional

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
        return self.build_for_step_generation_debug(
            retrieval_result=retrieval_result,
            feature_content=feature_content,
            language=language,
        )["context"]

    def build_for_step_generation_debug(
        self,
        retrieval_result: Optional[RetrievalResult],
        feature_content: str,
        language: Optional[str] = None,
    ) -> dict[str, Any]:
        """Converte resultados RAG em contexto e preserva o que foi usado.

        O retorno inclui:
          - `retrieved_examples`: todos os chunks recebidos do retriever, com scores.
          - `used_examples`: somente os chunks/grupos que entraram no contexto final.
          - `context`: string exata produzida por este builder.
        """
        debug = self._new_debug_payload(
            retrieval_result=retrieval_result,
            purpose="step_generation",
        )
        if not retrieval_result or not retrieval_result.chunks:
            return debug  # Sem RAG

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
                context, used_example = self._build_low_confidence_block_debug(low_conf)
                debug["context"] = context
                debug["context_chars"] = len(context)
                debug["used_examples"] = [used_example] if used_example else []
                debug["used_count"] = len(debug["used_examples"])
                debug["used_scores"] = [used_example["score"]] if used_example else []
                debug["selection"] = {
                    "mode": "low_confidence",
                    "min_similarity": self.min_similarity,
                    "low_confidence_min_similarity": self.low_confidence_min_similarity,
                }
                return debug
            best = max(scores) if scores else 0.0
            log.info(
                f"   📚 RAG: nenhum exemplo ≥ limiar {self.min_similarity:.2f} "
                f"(melhor={best:.2f}); contexto RAG vazio (no-op) — evita ruído cross-repo"
            )
            debug["selection"] = {
                "mode": "noop_below_threshold",
                "best_score": float(best),
                "min_similarity": self.min_similarity,
                "low_confidence_min_similarity": self.low_confidence_min_similarity,
            }
            return debug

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
            "# 📚 Similar scenario(s) from ANOTHER project (RAG) — approach reference:\n",
            "# Learn the STRUCTURE (GWT organization, how World/hooks/helpers are reused, how "
            "HTTP/assertions are called). Do NOT copy imports, helper names, routes, or APIs: "
            "the TARGET details come from the target repo itself (env/system code/deps below), "
            "not from this example.\n\n",
        ]
        total_chars = sum(len(p) for p in context_parts)
        added = 0
        used_examples: list[dict[str, Any]] = []
        for g in ranked[: self.max_examples]:
            if total_chars >= self.max_context_chars:
                break
            chunk = g["rep"]
            header = f"\n## Project {chunk.repository} — similarity {g['score']:.2f}\n"
            gherkin = self._format_paired_gherkin(chunk)
            code = self._join_group_step_defs(g["chunks"])
            lang_ext = self._get_file_extension(chunk.language)
            block = f"{header}{gherkin}```{lang_ext}\n{code}\n```\n"
            if total_chars + len(block) > self.max_context_chars and added > 0:
                break
            context_parts.append(block)
            total_chars += len(block)
            added += 1
            used_examples.append({
                "context_example_index": added,
                "score": float(g["score"]),
                "repository": chunk.repository,
                "feature_name": chunk.feature_name,
                "scenario_name": chunk.scenario_name,
                "language": chunk.language,
                "domain": chunk.domain,
                "chunks": [
                    self._chunk_debug_record(c, score, idx + 1)
                    for idx, (c, score) in enumerate(
                        sorted(
                            zip(g["chunks"], [self._score_for_chunk(scored, c) for c in g["chunks"]]),
                            key=lambda item: item[1],
                            reverse=True,
                        )
                    )
                ],
            })

        if added == 0:
            return debug

        log.info(
            f"   📚 RAG Context: {added} cenário(s) de outro projeto, {total_chars} chars "
            f"(limiar={self.min_similarity:.2f})"
        )
        context = "".join(context_parts)
        debug["context"] = context
        debug["context_chars"] = len(context)
        debug["used_examples"] = used_examples
        debug["used_count"] = len(used_examples)
        debug["used_scores"] = [
            float(chunk_info["score"])
            for example in used_examples
            for chunk_info in (example.get("chunks") or [])
        ]
        debug["selection"] = {
            "mode": "threshold_grouped",
            "min_similarity": self.min_similarity,
            "low_confidence_min_similarity": self.low_confidence_min_similarity,
            "max_examples": self.max_examples,
        }
        return debug

    def _build_low_confidence_block(self, low_conf: list) -> str:
        """Um único exemplo 'morno' (abaixo do limiar forte, acima do piso), rotulado
        como referência SÓ de estrutura.

        Base: RAG adaptativo/reflexivo (Self-RAG, Asai et al. 2023) — sinalizar a (baixa)
        relevância ao modelo em vez de corte binário, preservando sinal estrutural sem
        convidar à imitação de imports/APIs (a falha observada com exemplos de baixa sim).
        """
        return self._build_low_confidence_block_debug(low_conf)[0]

    def _build_low_confidence_block_debug(self, low_conf: list) -> tuple[str, dict[str, Any] | None]:
        chunk, score = max(low_conf, key=lambda cs: cs[1])
        header = (
            "# 📚 Example from ANOTHER project — ⚠️ LOW CONFIDENCE "
            f"(similarity {score:.2f}): use ONLY as a STRUCTURE reference (GWT organization; "
            "how World/hooks/helpers are reused). Do NOT copy imports, helper names, "
            "routes, APIs, or other concrete details; the target details come from the "
            "target repo itself.\n\n"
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
        return block, self._chunk_debug_record(chunk, score, 1)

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
            joined = joined[:max_chars].rstrip() + "\n# ... (example truncated)"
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
            return f"Covered scenario:\n```gherkin\n{snippet}\n```\n"
        if scenario:
            return f"Covered scenario: {scenario}\n"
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
        return self.build_for_error_correction_debug(
            retrieval_result=retrieval_result,
            error_message=error_message,
            language=language,
        )["context"]

    def build_for_error_correction_debug(
        self,
        retrieval_result: Optional[RetrievalResult],
        error_message: str,
        language: Optional[str] = None,
    ) -> dict[str, Any]:
        """Converte resultados RAG em contexto de correção com rastreio de scores."""
        debug = self._new_debug_payload(
            retrieval_result=retrieval_result,
            purpose="error_correction",
        )
        if not retrieval_result or not retrieval_result.chunks:
            return debug  # Sem RAG

        context_parts = [
            "# 📚 Correct Code Examples (RAG):\n",
            "# Use these examples as references for fixing the error.\n\n",
        ]

        total_chars = sum(len(p) for p in context_parts)
        examples_added = 0
        used_examples: list[dict[str, Any]] = []

        for i, (chunk, score) in enumerate(retrieval_result.get_top_k(3)):  # Menos exemplos para correção
            # Defesa em profundidade: nunca injetar exemplo de OUTRA família de linguagem
            # (paridade com build_for_step_generation). O filtro por TAG no vector store é
            # a 1ª linha; aqui garantimos que um alvo Ruby jamais receba exemplo JS mesmo
            # que o filtro upstream falhe (ex.: language vazio → filtro omitido).
            if not self._language_matches(language, getattr(chunk, "language", None)):
                continue
            if total_chars >= self.max_context_chars:
                break

            example_header = f"\n## Example {i+1}\n"
            lang_ext = self._get_file_extension(chunk.language)
            example_content = f"```{lang_ext}\n{chunk.content}\n```\n"

            example_str = example_header + example_content

            if total_chars + len(example_str) > self.max_context_chars:
                break

            context_parts.append(example_str)
            total_chars += len(example_str)
            examples_added += 1
            used_examples.append({
                **self._chunk_debug_record(chunk, score, i + 1),
                "context_example_index": examples_added,
            })

        if examples_added == 0:
            return debug  # nada da MESMA linguagem sobreviveu — não injeta cabeçalho órfão
        context = "".join(context_parts)
        debug["context"] = context
        debug["context_chars"] = len(context)
        debug["used_examples"] = used_examples
        debug["used_count"] = len(used_examples)
        debug["used_scores"] = [float(example["score"]) for example in used_examples]
        debug["selection"] = {
            "mode": "top_k_same_language",
            "max_examples": 3,
        }
        return debug
    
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
            "# 📚 Similar Project Examples (RAG):\n\n",
        ]
        
        total_chars = sum(len(p) for p in context_parts)
        
        # Para planning, mostra visão geral dos repos similares
        seen_repos = set()
        for chunk, score in retrieval_result.get_top_k(10):
            repo = chunk.repository
            if repo in seen_repos:
                continue
            
            seen_repos.add(repo)
            repo_info = f"- {repo} (similarity: {score:.2f})\n"
            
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

    def _new_debug_payload(
        self,
        retrieval_result: Optional[RetrievalResult],
        purpose: str,
    ) -> dict[str, Any]:
        scores = list(retrieval_result.scores or []) if retrieval_result else []
        chunks = list(retrieval_result.chunks or []) if retrieval_result else []
        return {
            "purpose": purpose,
            "retrieval_query": retrieval_result.query if retrieval_result else "",
            "total_retrieved": int(retrieval_result.total_retrieved or 0) if retrieval_result else 0,
            "retrieved_count": len(chunks),
            "retrieved_scores": [float(score) for score in scores],
            "retrieved_examples": [
                self._chunk_debug_record(chunk, score, index + 1)
                for index, (chunk, score) in enumerate(zip(chunks, scores))
            ],
            "used_count": 0,
            "used_scores": [],
            "used_examples": [],
            "context": "",
            "context_chars": 0,
            "selection": {"mode": "none"},
        }

    @classmethod
    def _chunk_debug_record(cls, chunk: Any, score: float, rank: int) -> dict[str, Any]:
        chunk_id = getattr(chunk, "chunk_id", None)
        if not chunk_id and hasattr(chunk, "get_id"):
            try:
                chunk_id = chunk.get_id()
            except Exception:
                chunk_id = None
        return {
            "rank": rank,
            "score": float(score),
            "chunk_id": chunk_id,
            "repository": getattr(chunk, "repository", None),
            "file_path": getattr(chunk, "file_path", None),
            "language": getattr(chunk, "language", None),
            "chunk_type": getattr(chunk, "chunk_type", None),
            "feature_name": getattr(chunk, "feature_name", None),
            "scenario_name": getattr(chunk, "scenario_name", None),
            "domain": getattr(chunk, "domain", None),
            "metadata": cls._json_safe(getattr(chunk, "metadata", {}) or {}),
            "feature_text": getattr(chunk, "feature_text", None),
            "content": getattr(chunk, "content", "") or "",
        }

    @staticmethod
    def _score_for_chunk(scored: list, target_chunk: Any) -> float:
        for chunk, score in scored:
            if chunk is target_chunk:
                return float(score)
        return 0.0

    @staticmethod
    def _json_safe(value: Any) -> Any:
        try:
            json.dumps(value, ensure_ascii=False)
            return value
        except TypeError:
            if isinstance(value, dict):
                return {str(k): RAGContextBuilder._json_safe(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [RAGContextBuilder._json_safe(v) for v in value]
            return str(value)

"""
CorrectionAgent — Correção e revisão de qualidade de step definitions.

Responsabilidades:
- Receber código gerado + log de erro Docker + ErrorHistory completo
- Analisar estruturalmente o erro (ErrorAnalysis)
- Usar o histórico COMPLETO de tentativas anteriores para não repetir erros
- Corrigir o código de forma cirúrgica e completa
- Retornar o arquivo corrigido

O CorrectionAgent NÃO gera do zero — sempre parte do código existente e corrige.
"""

from __future__ import annotations

import json
import re
from typing import Any, List, Optional

from src.agents.base_agent import BaseAgent
from src.agents.planning_agent import ExecutionPlan
from src.agents.project_tools import (
    error_classification_tool,
    get_correction_tools,
    language_guard_tool,
    patch_scope_tool,
)
from src.core.diff_system import CodeDiff, DiffOperation, SearchReplaceEdit, compute_similarity
from src.core.error_analysis import ErrorAnalysis, ErrorHistory
from src.utils.code_extractor import (
    CODE_END_MARKER,
    CODE_START_MARKER,
    contains_generation_artifacts,
    extract_code,
    is_conversational_response,
    sanitize_code_artifacts,
)
from src.utils.logger import log


_EXT_LANG = {".ts": "typescript", ".js": "javascript", ".java": "java", ".rb": "ruby"}

_SYSTEM_PROMPT_TEMPLATE = """\
You fix one broken {language} Cucumber step-definition file.

Rules:
- Preserve working code when possible
- Fix syntax first, then step-matching/runtime issues
- Return the complete corrected file
- No placeholders, no TODO, no pending/undefined stubs
- Use only libraries available in the project
- Return code only between {code_start} and {code_end}
- Do not explain the code
"""

_DIFF_SYSTEM_PROMPT_TEMPLATE = """\
Generate structured JSON patches for broken {language} Cucumber step-definition code.

Output: valid JSON array only. Each item must contain:
- operation: "replace" | "insert" | "delete" | "append"
- old_code: exact code to find (null for insert/append)
- new_code: replacement code (null for delete)
- reason: brief explanation
- context_before: optional line before match
- context_after: optional line after match

Rules:
- Keep edits minimal and surgical
- Preserve working code
- Keep output in valid {language}
- No full-file rewrite inside a diff
- No markdown, no prose, no trailing commas
"""

_SEARCH_REPLACE_SYSTEM_PROMPT_TEMPLATE = """\
Produce only SEARCH/REPLACE edits for a {language} Cucumber step-definition file.

Return one or more blocks exactly in this format:
<<<<<<< SEARCH
exact old code snippet
=======
new replacement code snippet
>>>>>>> REPLACE

Rules:
- SEARCH must match the current file exactly
- REPLACE must be valid {language}
- Prefer the smallest edit that fixes the failure
- No prose, no markdown, no extra text
- If no fix is possible, return an empty string
"""


class CorrectionAgent(BaseAgent):
    """
    Agente de correção e revisão de qualidade.

    Usa o histórico completo de erros para aprender com tentativas anteriores
    e evitar ciclos de correção que não avançam.
    
    Suporta dois modos:
    - analyze_and_diff(): Retorna lista de diffs (mudanças cirúrgicas) - NOVO
    - correct(): Retorna código completo corrigido - LEGADO (fallback)
    """

    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None, use_diffs: bool = True, use_memory: bool = True):
        # System prompt genérico - será substituído por versão específica da linguagem nos métodos
        super().__init__(
            llm, 
            tools=get_correction_tools(), 
            system_prompt="You are an expert in correcting BDD test code with Cucumber.", 
            timeout_seconds=timeout_seconds,
            use_memory=use_memory  # NOVO: Habilita memória por padrão
        )
        self.use_diffs = use_diffs

    @staticmethod
    def _normalize_language(plan: ExecutionPlan) -> str:
        language = (plan.language or "unknown").lower()
        if language == "nodejs":
            return "typescript" if plan.file_extension == ".ts" else "javascript"
        return language

    def _supports_json_mode(self) -> bool:
        caps = getattr(self.llm, "_brin_capabilities", None)
        if caps is None:
            return True
        return bool(getattr(caps, "supports_json_mode", False))

    def _invoke_diff_llm(self, system_prompt: str, prompt: str) -> str:
        """Invoca o LLM para geração de diffs e retorna texto bruto."""
        if not hasattr(self, "supports_native_tools"):
            from langchain_core.messages import HumanMessage, SystemMessage
            raw = self.llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt),
            ])
            return raw.content if hasattr(raw, "content") else str(raw)
        return self.invoke_with_optional_tools(
            user_input=prompt,
            system_prompt=system_prompt,
        )

    def _build_tool_insights(self, language: str, current_code: str, error_log: str) -> str:
        sections = ["## Tool Insights (correction-focused)"]
        try:
            sections.append("error_classification_tool=" + error_classification_tool.invoke({"error_log": error_log}))
        except Exception:
            pass
        try:
            sections.append(
                "patch_scope_tool="
                + patch_scope_tool.invoke(
                    {"current_code": current_code, "error_log": error_log, "radius_lines": 25}
                )
            )
        except Exception:
            pass
        try:
            sections.append(
                "language_guard_tool="
                + language_guard_tool.invoke(
                    {"code": current_code[:4000], "expected_language": language}
                )
            )
        except Exception:
            pass
        if len(sections) == 1:
            return ""
        return "\n".join(sections)

    def _compact_prompt_block(self, text: Optional[str], max_chars: int) -> str:
        if not text:
            return ""
        compact = re.sub(r"\n{3,}", "\n\n", str(text).strip())
        return compact[:max_chars]

    def analyze_and_diff(
        self,
        plan: ExecutionPlan,
        current_code: str,
        error_log: str,
        error_history: ErrorHistory,
        rag_context: Optional[str] = None,
    ) -> List[CodeDiff]:
        """
        Analisa o erro e retorna lista de diffs (mudanças cirúrgicas).
        
        Este é o NOVO modo otimizado que gera apenas as mudanças necessárias
        ao invés de regenerar o arquivo completo.
        
        Args:
            plan:          ExecutionPlan com contexto do projeto
            current_code:  Código que falhou
            error_log:     Log completo do Docker
            error_history: Histórico de todas as tentativas
            rag_context:   Contexto opcional do RAG com exemplos similares
            
        Returns:
            Lista de CodeDiff com as correções necessárias
            
        Raises:
            ValueError: Se não conseguir gerar diffs válidos
        """
        log.info(f"  🔧 CorrectionAgent: analisando e gerando diffs (tentativa {error_history.attempt_count + 1})...")
        
        # Análise estruturada do erro
        analysis = ErrorAnalysis(error_log)
        log.info(f"  🔎 Categoria do erro: {analysis.primary_category or 'desconhecida'}")
        if analysis.missing_modules:
            log.info(f"  🚫 Módulos inválidos: {analysis.missing_modules}")
        
        # CORRIGIDO: Usa a linguagem do plano
        language = self._normalize_language(plan)
        supports_json_mode = self._supports_json_mode()
        steps_list = "\n".join(f"  - {s}" for s in plan.steps_to_implement)
        error_struct = analysis.format_for_prompt()
        
        history_ctx = error_history.format_deduplicated_summary(max_chars=500)
        plan_summary = "\n".join(filter(None, [
            f"Scenario: {plan.scenario_name}",
            f"Language: {language}",
            self._compact_prompt_block(plan.lang_context, 500),
            self._compact_prompt_block(plan.deps_context, 800),
        ]))
        rag_section = (rag_context or "").strip()
        rag_block = f"\nReference fixes:\n{rag_section}\n" if rag_section else ""
        feature_block = (
            f"\nFeature file (complete):\n{plan.feature_content}\n"
            if getattr(plan, "feature_content", None)
            else ""
        )
        system_code_block = (
            f"\nSystem code context:\n{plan.system_code_summary}\n"
            if getattr(plan, "system_code_summary", None) and plan.system_code_summary != "_Nenhum arquivo de sistema_"
            else ""
        )
        
        compact_guardrails = ""
        if not supports_json_mode:
            compact_guardrails = """
7. MAX 2 diffs por resposta
8. old_code/new_code com no máximo 220 chars cada
9. Evite blocos longos — prefira SEARCH/REPLACE no pipeline para mudanças maiores
"""

        prompt = f"""\
{plan_summary}

Exact step patterns:
{steps_list}

Current failing code:
{current_code}

{error_struct}

Recent error log:
{error_log[-1500:]}

{history_ctx}
{feature_block}
{system_code_block}
{rag_block}

Task:
Generate a JSON array of minimal diffs that fixes the failure.
All corrections must stay in {language}.

Regras:
1. Não reescreva o arquivo inteiro em um único diff
2. Preserve código já válido
3. Use apenas dependências disponíveis
{compact_guardrails}

Responda APENAS com o JSON array de diffs, sem markdown, sem explicações extras.
"""
        
        diff_system_prompt = _DIFF_SYSTEM_PROMPT_TEMPLATE.format(
            language=language,
        )

        response_text = self._invoke_diff_llm(diff_system_prompt, prompt)
        log.debug(f"  🔍 RAW LLM response (primeiros 500 chars): {response_text[:500]}")
        
        # Parse JSON response
        try:
            diffs = self._parse_diffs_from_response(response_text)
            log.info(f"  📋 Gerados {len(diffs)} diffs para aplicar")
            
            # Log cada diff
            for i, diff in enumerate(diffs, 1):
                log.info(f"    {i}. [{diff.operation.value}] {diff.reason[:60]}")
            
            return diffs
            
        except Exception as e:
            log.error(f"  ❌ Erro ao parsear diffs: {e}")
            log.warning(f"  Response recebida: {response_text[:1000]}")
            if not supports_json_mode:
                raise ValueError(
                    f"Modelo sem JSON mode retornou diff inválido; fallback para outra estratégia: {e}"
                )
            log.warning("  🔄 Retry: regenerando diffs em modo compacto anti-truncation...")

            compact_prompt = f"""\
JSON FAILURE DETECTED. Your previous response was invalid/truncated JSON.

Return a NEW valid JSON array of diffs for this {language} code.

HARD CONSTRAINTS (must follow):
1) Return MAX 2 diffs
2) Each "old_code" and "new_code" MUST be <= 240 chars
3) Use escaped newlines (\\n) inside JSON strings; never break a string mid-line
4) Do NOT include full-file rewrites inside a diff
5) Prefer surgical changes (replace/delete single lines or tiny blocks)
6) Output raw JSON array only (no markdown, no explanations)

Project:
{plan_summary}

Steps:
{steps_list}

Current code ({language}, truncated):
{current_code[:1800]}{"\\n[... truncado ...]" if len(current_code) > 1800 else ""}

Error summary:
{error_struct}

Recent log excerpt:
{error_log[-1000:]}
"""
            retry_response = self._invoke_diff_llm(diff_system_prompt, compact_prompt)
            log.debug(f"  🔍 RAW LLM retry (primeiros 500 chars): {retry_response[:500]}")

            try:
                diffs = self._parse_diffs_from_response(retry_response)
                log.info(f"  ✅ Retry gerou {len(diffs)} diff(s) válidos")
                for i, diff in enumerate(diffs, 1):
                    log.info(f"    {i}. [{diff.operation.value}] {diff.reason[:60]}")
                return diffs
            except Exception as retry_error:
                log.error(f"  ❌ Retry também falhou ao parsear diffs: {retry_error}")
                log.warning(f"  Retry response recebida: {retry_response[:1000]}")
                raise ValueError(f"Não foi possível gerar diffs válidos: {retry_error}")
    
    def _parse_diffs_from_response(self, response: str) -> List[CodeDiff]:
        """
        Parse da resposta LLM para extrair lista de CodeDiff.
        
        Trata casos onde o LLM retorna JSON dentro de markdown ou com texto extra.
        Agora com recuperação de JSON parcial quando a resposta vem truncada.
        """
        original_response = response
        
        # Remove markdown code blocks se houver
        response = re.sub(r"```json\s*", "", response)
        response = re.sub(r"```\s*", "", response)
        response = response.strip()
        
        # Tenta isolar o bloco JSON principal (evita texto extra antes/depois)
        start = response.find("[")
        if start != -1:
            end = response.rfind("]")
            response = response[start:end + 1] if end != -1 and end > start else response[start:]
        
        try:
            diffs_data = json.loads(response)
        except json.JSONDecodeError as e:
            log.warning(f"  ⚠️  Erro inicial de JSON: {e}")
            
            # Tenta limpar caracteres problemáticos
            cleaned = response.replace("\n", " ").replace("\t", " ")
            # Remove espaços extras
            cleaned = re.sub(r'\s+', ' ', cleaned)
            # Remove trailing commas
            cleaned = re.sub(r',\s*([}\]])', r'\1', cleaned)
            # Fix common issues
            cleaned = cleaned.replace('\\n', '\\\\n')  # Escape newlines in strings
            
            try:
                diffs_data = json.loads(cleaned)
                log.info("  ✓ JSON corrigido com sucesso após limpeza")
            except json.JSONDecodeError as e2:
                log.error(f"  ❌ JSON ainda inválido após limpeza: {e2}")
                # Última tentativa: recuperar objetos JSON válidos mesmo com resposta truncada
                recovered = self._recover_partial_diffs(response)
                if recovered:
                    log.warning(f"  ⚠️  JSON truncado detectado, recuperados {len(recovered)} diff(s) válidos")
                    diffs_data = recovered
                else:
                    log.error(f"  Response original (primeiros 500 chars): {original_response[:500]}")
                    raise ValueError(f"Resposta não é JSON válido: {e2}")
        
        if isinstance(diffs_data, dict):
            # Alguns modelos retornam objeto único em vez de array
            diffs_data = [diffs_data]
        
        if not isinstance(diffs_data, list):
            raise ValueError("Resposta JSON deve ser um array (ou objeto único)")
        
        # Converte para CodeDiff objects
        diffs = []
        for idx, item in enumerate(diffs_data):
            try:
                operation = DiffOperation(item.get("operation", "replace"))
                
                # Sanitiza old_code e new_code para evitar problemas
                old_code = item.get("old_code")
                new_code = item.get("new_code")
                if isinstance(old_code, str):
                    old_code = sanitize_code_artifacts(old_code)
                if isinstance(new_code, str):
                    new_code = sanitize_code_artifacts(new_code)
                if (
                    isinstance(old_code, str) and contains_generation_artifacts(old_code)
                ) or (
                    isinstance(new_code, str) and contains_generation_artifacts(new_code)
                ):
                    raise ValueError("diff contém artefatos de formatação inválidos")
                
                # Valida que códigos não estão truncados
                if old_code and len(old_code) > 1000:
                    log.warning(f"  ⚠️  Diff {idx+1}: old_code muito longo ({len(old_code)} chars), truncando...")
                    old_code = old_code[:1000]
                
                if new_code and len(new_code) > 1000:
                    log.warning(f"  ⚠️  Diff {idx+1}: new_code muito longo ({len(new_code)} chars), truncando...")
                    new_code = new_code[:1000]
                
                diff = CodeDiff(
                    operation=operation,
                    old_code=old_code,
                    new_code=new_code,
                    reason=item.get("reason", ""),
                    context_before=item.get("context_before"),
                    context_after=item.get("context_after"),
                    line_number=item.get("line_number"),
                )
                diff.validate()
                diffs.append(diff)
            except Exception as e:
                log.warning(f"  ⚠️  Diff {idx+1} inválido ignorado: {e} | Item: {item}")
                continue
        
        if not diffs:
            raise ValueError("Nenhum diff válido gerado")
        
        return diffs

    def _recover_partial_diffs(self, response: str) -> List[dict]:
        """
        Recupera diffs válidos de um array JSON truncado.
        
        Exemplo de entrada truncada:
        [
          {...},
          {
        """
        text = response.strip()
        if not text:
            return []
        
        # Normaliza para o conteúdo interno do array
        if text.startswith("["):
            text = text[1:]
        
        decoder = json.JSONDecoder()
        idx = 0
        recovered: List[dict] = []
        
        while idx < len(text):
            # Avança por separadores
            while idx < len(text) and text[idx] in " \r\n\t,":
                idx += 1
            
            if idx >= len(text):
                break
            
            if text[idx] == "]":
                break
            
            if text[idx] != "{":
                next_obj = text.find("{", idx)
                if next_obj == -1:
                    break
                idx = next_obj
            
            try:
                item, next_idx = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                # Se falhou no próximo item, mantemos os já recuperados
                break
            
            if isinstance(item, dict):
                recovered.append(item)
            idx = next_idx
        
        return recovered

    def analyze_and_search_replace(
        self,
        plan: ExecutionPlan,
        current_code: str,
        error_log: str,
        error_history: ErrorHistory,
        rag_context: Optional[str] = None,
    ) -> List[SearchReplaceEdit]:
        """
        Gera patches determinísticos SEARCH/REPLACE (CAT+EDIT).
        """
        analysis = ErrorAnalysis(error_log)
        language = self._normalize_language(plan)
        steps_list = "\n".join(f"  - {s}" for s in plan.steps_to_implement)
        history_ctx = error_history.format_deduplicated_summary(max_chars=350)
        error_struct = analysis.format_for_prompt()

        # CAT (contexto alvo): arquivo completo + erro resumido
        cat_context = current_code
        rag_section = (rag_context or "").strip()
        rag_block = f"\nReference fixes:\n{rag_section}\n" if rag_section else ""
        feature_block = (
            f"\nFeature file (complete):\n{plan.feature_content}\n"
            if getattr(plan, "feature_content", None)
            else ""
        )
        system_code_block = (
            f"\nSystem code context:\n{plan.system_code_summary}\n"
            if getattr(plan, "system_code_summary", None) and plan.system_code_summary != "_Nenhum arquivo de sistema_"
            else ""
        )

        prompt = f"""\
Scenario: {plan.scenario_name}
Language: {language}

Exact step patterns:
{steps_list}

Current file:
{cat_context}

Structured error:
{error_struct}

Recent error log:
{error_log[-1200:]}

Attempt history summary:
{history_ctx}
{feature_block}
{system_code_block}
{rag_block}

Generate SEARCH/REPLACE patches only.
Use this order: first fix syntax blockers, then undefined/pending steps.
Do not rewrite the full file.
"""

        system_prompt = _SEARCH_REPLACE_SYSTEM_PROMPT_TEMPLATE.format(language=language)
        response_text = self._invoke_diff_llm(system_prompt, prompt)
        edits = self._parse_search_replace_from_response(response_text)
        if not edits:
            raise ValueError("Nenhum SEARCH/REPLACE válido gerado")
        return edits

    def _parse_search_replace_from_response(self, response: str) -> List[SearchReplaceEdit]:
        """Parse de blocos <<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE."""
        blocks = re.findall(
            r"<<<<<<<\s*SEARCH\s*\n([\s\S]*?)\n=======\n([\s\S]*?)\n>>>>>>>[ \t]*REPLACE",
            response,
            flags=re.IGNORECASE,
        )
        edits: List[SearchReplaceEdit] = []
        for search, replace in blocks:
            edit = SearchReplaceEdit(
                search=search.rstrip("\n"),
                replace=replace.rstrip("\n"),
                reason="llm_search_replace",
            )
            try:
                edit.validate()
            except Exception:
                continue
            edits.append(edit)
        return edits

    def correct(
        self,
        plan: ExecutionPlan,
        current_code: str,
        error_log: str,
        error_history: ErrorHistory,
        rag_context: Optional[str] = None,
    ) -> str:
        """
        Corrige o código com base no erro atual e no histórico completo.

        Args:
            plan:          ExecutionPlan com contexto do projeto
            current_code:  Código que falhou (gerado na tentativa atual)
            error_log:     Log completo do Docker da tentativa atual
            error_history: Histórico COMPLETO de todas as tentativas anteriores
            rag_context:   Contexto opcional do RAG com exemplos similares

        Returns:
            Código corrigido (arquivo completo)
        """
        log.info(f"  🔧 CorrectionAgent: corrigindo (tentativa {error_history.attempt_count + 1})...")

        # Análise estruturada do erro atual
        analysis = ErrorAnalysis(error_log)
        log.info(f"  🔎 Categoria do erro: {analysis.primary_category or 'desconhecida'}")
        if analysis.missing_modules:
            log.info(f"  🚫 Módulos inválidos: {analysis.missing_modules}")

        # CORRIGIDO: Usa a linguagem do plano
        language = self._normalize_language(plan)
        ext_lang     = _EXT_LANG.get(plan.file_extension, "")
        steps_list   = "\n".join(f"  - {s}" for s in plan.steps_to_implement)
        error_struct = analysis.format_for_prompt()
        history_ctx  = error_history.format_deduplicated_summary(max_chars=600)

        plan_summary = "\n".join(filter(None, [
            f"Scenario: {plan.scenario_name}",
            f"Language: {language}",
            self._compact_prompt_block(plan.lang_context, 500),
            self._compact_prompt_block(plan.deps_context, 800),
        ]))
        
        # NOVO: System prompt adaptado à linguagem
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(
            language=language,
            code_start=CODE_START_MARKER,
            code_end=CODE_END_MARKER,
        )
        
        # Adicionar contexto RAG se disponível
        rag_section = (rag_context or "").strip()
        rag_block = f"\nReference fixes:\n{rag_section}\n" if rag_section else ""
        feature_block = (
            f"\nFeature file (complete):\n{plan.feature_content}\n"
            if getattr(plan, "feature_content", None)
            else ""
        )
        system_code_block = (
            f"\nSystem code context:\n{plan.system_code_summary}\n"
            if getattr(plan, "system_code_summary", None) and plan.system_code_summary != "_Nenhum arquivo de sistema_"
            else ""
        )

        prompt = f"""\
{plan_summary}

Exact step patterns that must remain implemented:
{steps_list}

Current failing file:
{current_code}

{error_struct}

Recent error log:
{error_log[-1800:]}

{history_ctx}
{feature_block}
{system_code_block}
{rag_block}

Instructions:
- Fix the observed failure without deleting valid steps
- Keep the step text exactly aligned with the feature
- Remove invalid imports instead of inventing new packages
- Prefer the smallest safe correction
- Return the complete corrected file between {CODE_START_MARKER} and {CODE_END_MARKER}
- The output must remain valid {language}
"""

        corrected = ""
        for correction_try in range(1, 3):
            raw = self.invoke_with_optional_tools(
                user_input=prompt,
                system_prompt=system_prompt,
            )
            log.debug(f"  🔍 RAW LLM response (primeiros 500 chars): {raw[:500]}")

            if is_conversational_response(raw):
                prompt += (
                    "\n\nSua resposta anterior foi conversacional e inválida. "
                    f"Responda APENAS entre {CODE_START_MARKER} e {CODE_END_MARKER}."
                )
                continue

            corrected = sanitize_code_artifacts(extract_code(raw))
            if not corrected:
                prompt += (
                    "\n\nNão foi possível extrair código da resposta anterior. "
                    f"Responda apenas com {CODE_START_MARKER}...{CODE_END_MARKER}."
                )
                continue

            if len(corrected) < len(current_code) * 0.4:
                log.warning(
                    f"  ⚠️  Correção suspeita ({len(corrected)} chars vs {len(current_code)} original)"
                )
                prompt += "\n\nA resposta anterior estava curta/incompleta. Reenvie o arquivo completo."
                corrected = ""
                continue
            if contains_generation_artifacts(corrected):
                prompt += (
                    "\n\nA resposta anterior contém marcadores ou fences inválidos. "
                    f"Retorne somente código entre {CODE_START_MARKER} e {CODE_END_MARKER}."
                )
                corrected = ""
                continue
            break

        if not corrected:
            log.warning("  🔄 Tentando correção forçada...")
            corrected = self._force_full_correction(current_code, error_log, ext_lang, language)

        if not corrected or not corrected.strip():
            log.warning("  ⚠️  CorrectionAgent retornou código vazio — raising para o pipeline lidar.")
            raise ValueError("CorrectionAgent não conseguiu produzir código válido")

        if self._is_language_contaminated(corrected, language):
            raise ValueError(f"CorrectionAgent gerou código contaminado por outra linguagem ({language})")

        log.info(f"  📄 Código corrigido: {len(corrected.splitlines())} linhas / {len(corrected)} chars")
        return corrected

    def _force_full_correction(self, current_code: str, error_log: str, ext_lang: str, language: str) -> str:
        """Prompt mínimo e direto — pede o arquivo completo de forma inequívoca."""
        error_summary = "\n".join(
            line for line in error_log.splitlines()
            if any(kw in line.lower() for kw in ("error", "fail", "not defined", "cannot find"))
        )[-1500:]

        prompt = f"""\
The {language} code below failed with this error:
---ERROR---
{error_summary}
---END OF ERROR---

FAILING CODE ({language}):
```{ext_lang}
{current_code[:6000]}
```

TASK: Rewrite the COMPLETE and FUNCTIONAL file with the correction applied.
Requirements:
- Output the FULL file with ALL step definitions
- Fix the error while maintaining all logic
- Respond only between {CODE_START_MARKER} and {CODE_END_MARKER}
- NO explanations outside code markers
- NO Portuguese text
- CRITICAL: The code MUST be in {language} - DO NOT switch to any other language

Start your response with the first {language} statement (import/require/package/etc):
"""
        
        # Usa system prompt adaptado à linguagem
        from langchain_core.messages import HumanMessage, SystemMessage
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(
            language=language,
            code_start=CODE_START_MARKER,
            code_end=CODE_END_MARKER,
        )
        
        raw_response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt),
        ])
        
        raw = raw_response.content if hasattr(raw_response, "content") else str(raw_response)
        log.debug(f"  🔍 RAW force_correction response (primeiros 500 chars): {raw[:500]}")
        if is_conversational_response(raw):
            return ""
        extracted = extract_code(raw)
        log.debug(f"  📤 Extracted code: {len(extracted)} chars, {len(extracted.splitlines())} linhas")
        
        # Validação: o código deve ter pelo menos alguns imports/declarações
        if extracted and len(extracted) > 50:
            # Palavras-chave por linguagem
            keywords_by_lang = {
                "ruby": ["require", "def", "Given", "When", "Then", "end", "class", "module"],
                "typescript": ["import", "const", "let", "function", "Given", "When", "Then", "class", "interface"],
                "javascript": ["import", "require", "const", "let", "var", "function", "Given", "When", "Then", "class"],
                "java": ["import", "class", "public", "private", "void", "Given", "When", "Then", "@"],
            }
            
            lang_key = language.lower()
            expected_keywords = keywords_by_lang.get(lang_key, ["import", "def", "function", "class"])
            
            has_code_keywords = any(kw in extracted for kw in expected_keywords)
            if not has_code_keywords:
                log.error(f"  ❌ Código extraído não contém keywords válidos de {language}: {extracted[:200]}")
                return ""
        
        return extracted

    def _is_language_contaminated(self, code: str, expected_language: str) -> bool:
        expected = expected_language.lower()
        if expected == "ruby":
            return bool(
                re.search(r"\bimport\s+{", code)
                or re.search(r"\bconst\s+\w+\s*=", code)
                or re.search(r"@Given\(", code)
            )
        if expected in ("typescript", "javascript"):
            return bool(
                re.search(r"\bdo\s+\|", code)
                or re.search(r"\bend\s*$", code, re.MULTILINE)
                or (re.search(r"@Given\(", code) and not re.search(r"@cucumber/cucumber", code))
            )
        if expected == "java":
            return bool(
                re.search(r"import\s+{.*}\s+from", code)
                or re.search(r"\bdo\s+\|", code)
            )
        return False

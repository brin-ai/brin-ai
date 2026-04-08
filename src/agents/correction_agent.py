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
from src.core.diff_system import CodeDiff, DiffOperation, compute_similarity
from src.core.error_analysis import ErrorAnalysis, ErrorHistory
from src.utils.code_extractor import extract_code
from src.utils.logger import log


_EXT_LANG = {".ts": "typescript", ".js": "javascript", ".java": "java", ".rb": "ruby"}

_SYSTEM_PROMPT_TEMPLATE = """\
You are a world-class {language} debugging expert specialized in fixing Cucumber BDD step definitions.

MISSION: Fix broken code with surgical precision while maintaining all functionality.

CONTEXT:
- Language: {language}
- Task: Correct failing step definitions
- Input: Failed code + error logs + attempt history
- Output: Complete corrected file in {language}

CORRECTION PRINCIPLES:

1. Preserve Intent:
   • Keep all step definitions
   • Maintain business logic
   • Fix only what's broken

2. Common Fixes:
   • Syntax errors: unclosed strings, brackets, blocks
   • Missing dependencies: use available alternatives
   • Incorrect patterns: match .feature file exactly
   • Type errors: proper {language} typing

3. Error Categories:
   • Module errors → Remove import or use available module
   • Syntax errors → Fix with valid {language} syntax
   • Undefined steps → Verify pattern matches feature file
   • Runtime errors → Add proper error handling

OUTPUT REQUIREMENTS:
• Complete, corrected {language} file
• All steps implemented (no placeholders)
• Syntactically valid (no unclosed strings/brackets)
• Pure source code only (no markdown, no explanations)

CRITICAL: Your output must be executable {language} code that compiles and runs successfully."""

_DIFF_SYSTEM_PROMPT_TEMPLATE = """\
You are an expert code analysis AI that generates structured JSON patches for {language} code fixes.

MISSION: Analyze broken code and output a valid JSON array of minimal, surgical fixes.

INPUT:
- Failed {language} code
- Error logs and analysis
- Previous attempt history

OUTPUT: Valid JSON array ONLY. Each fix is a JSON object with these fields:
- operation: "replace" | "insert" | "delete" | "append"
- old_code: exact code to find (null for insert/append)
- new_code: replacement code (null for delete)
- reason: brief explanation
- context_before: optional line before match
- context_after: optional line after match

JSON GENERATION RULES:

1. Escape Special Characters:
   • Use \\" for quotes inside strings
   • Use \\n for newlines in code snippets
   • Use \\\\ for backslashes
   • Ensure all strings are properly closed

2. Valid JSON Structure:
   ```json
   [
     {{
       "operation": "replace",
       "old_code": "line with error",
       "new_code": "corrected line",
       "reason": "fix description"
     }}
   ]
   ```

3. Minimal Changes:
   • Fix ONLY the broken parts
   • Keep working code untouched
   • One diff per distinct issue

4. {language} Correctness:
   • All new_code must be valid {language} syntax
   • Match the language's coding style
   • Use proper {language} constructs

CRITICAL REQUIREMENTS:
✓ Output MUST be valid, parseable JSON
✓ All strings MUST be properly closed with matching quotes
✓ All brackets MUST be balanced
✓ No trailing commas in JSON
✓ No markdown, no explanations outside JSON
✓ Test your JSON mentally before outputting

Example valid response:
```json
[
  {{
    "operation": "replace",
    "old_code": "require 'nonexistent'",
    "new_code": "require 'net/http'",
    "reason": "Replace missing gem with standard library"
  }}
]
```

NOW: Generate valid JSON array of fixes for the {language} code below."""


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
            tools=[], 
            system_prompt="You are an expert in correcting BDD test code with Cucumber.", 
            timeout_seconds=timeout_seconds,
            use_memory=use_memory  # NOVO: Habilita memória por padrão
        )
        self.use_diffs = use_diffs
        self._diff_llm = None  # LLM separada para modo diff (com system prompt diferente)
    
    def _get_language_examples(self, language: str) -> tuple[str, str]:
        """Retorna exemplos de código antigo e novo para a linguagem especificada."""
        examples = {
            "typescript": ("import axios from 'axios-mock';", "import axios from 'axios';"),
            "javascript": ("const axios = require('axios-mock');", "const axios = require('axios');"),
            "ruby": ("require 'non_existent_gem'", "require 'net/http'"),
            "java": ("import com.example.NonExistent;", "import com.example.HttpClient;"),
        }
        return examples.get(language.lower(), ("// old code", "// new code"))

    def _invoke_diff_llm(self, system_prompt: str, prompt: str) -> str:
        """Invoca o LLM para geração de diffs e retorna texto bruto."""
        from langchain_core.messages import HumanMessage, SystemMessage

        raw = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt),
        ])
        return raw.content if hasattr(raw, "content") else str(raw)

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
        language = plan.language or "unknown"
        ext_lang = _EXT_LANG.get(plan.file_extension, "")
        steps_list = "\n".join(f"  - {s}" for s in plan.steps_to_implement)
        error_struct = analysis.format_for_prompt()
        
        # NOVO: Usa resumo deduplicado (mais eficiente)
        history_ctx = error_history.format_deduplicated_summary(max_chars=1000)
        
        plan_summary = "\n".join([
            f"## Repositório: {plan.repository} | Cenário: \"{plan.scenario_name}\"",
            f"## Linguagem: {language}",
            plan.lang_context,
            plan.deps_context,
        ])
        
        # Adicionar contexto RAG se disponível
        rag_section = ""
        if rag_context:
            rag_section = f"""
---

## Similar Correction Examples from Past Projects:
{rag_context}

Use these examples to guide your corrections.

---
"""
        
        prompt = f"""\
{plan_summary}

## Steps implementados (padrões do .feature):
{steps_list}

---

## Código atual que falhou ({language}):
```{ext_lang}
{current_code[:4000]}{"\\n[... truncado ...]" if len(current_code) > 4000 else ""}
```

---

{error_struct}

## Log de erro (últimas 2000 chars):
```
{error_log[-2000:]}
```

---

{history_ctx}

{rag_section}

## Tarefa:
Analise o erro e gere um array JSON com os diffs necessários para corrigir.
Cada diff deve ser MÍNIMO e CIRÚRGICO — apenas a mudança específica que resolve o erro.
CRITICAL: All corrections MUST be in {language}. DO NOT switch to another language.

Regras:
1. Para módulo/gem/package inexistente: DELETE o import/require
2. Para erro de sintaxe: REPLACE apenas a linha/bloco problemático com sintaxe correta de {language}
3. Para step indefinido: verificar se pattern está correto antes de mudar
4. NÃO repita erros das tentativas anteriores
5. Use SOMENTE dependências disponíveis
6. MANTENHA o código em {language} - NUNCA mude para outra linguagem

Responda APENAS com o JSON array de diffs, sem markdown, sem explicações extras.
"""
        
        # Gera exemplos de código específicos da linguagem
        example_old, example_new = self._get_language_examples(language)
        diff_system_prompt = _DIFF_SYSTEM_PROMPT_TEMPLATE.format(
            language=language,
            example_old=example_old,
            example_new=example_new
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
```{ext_lang}
{current_code[:2000]}{"\\n[... truncado ...]" if len(current_code) > 2000 else ""}
```

Error summary:
{error_struct}

Recent log excerpt:
```
{error_log[-1200:]}
```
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
        language = plan.language or "unknown"
        ext_lang     = _EXT_LANG.get(plan.file_extension, "")
        steps_list   = "\n".join(f"  - {s}" for s in plan.steps_to_implement)
        error_struct = analysis.format_for_prompt()
        history_ctx  = error_history.format_for_prompt(max_log_chars=1500)

        # Contexto resumido do plano (sem repetir tudo)
        plan_summary = "\n".join([
            f"## Repositório: {plan.repository} | Cenário: \"{plan.scenario_name}\"",
            f"## Linguagem: {language}",
            plan.lang_context,
            plan.deps_context,
        ])
        
        # NOVO: System prompt adaptado à linguagem
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(language=language)
        
        # Adicionar contexto RAG se disponível
        rag_section = ""
        if rag_context:
            rag_section = f"""
---

## Similar Correction Examples from Past Projects:
{rag_context}

Use these examples as reference for fixing similar issues.

---
"""

        prompt = f"""\
{plan_summary}

## Steps que devem estar implementados (padrões EXATOS do .feature):
{steps_list}

---

## Código que falhou (tentativa atual - em {language}):
```{ext_lang}
{current_code[:6000]}{"\\n[... truncado ...]" if len(current_code) > 6000 else ""}
```

---

{error_struct}

## Log de erro completo (últimas 3000 chars):
```
{error_log[-3000:]}
```

---

{history_ctx}

{rag_section}

## Instruções para correção:
1. Analise o erro estruturado acima e o histórico de tentativas.
2. NÃO repita os mesmos erros das tentativas anteriores.
3. Se o erro for módulo/gem/package inexistente: REMOVA o import/require completamente.
4. Se for erro de sintaxe: corrija mantendo a lógica dos steps em {language}.
5. Se for step indefinido: verifique que o padrão CORRESPONDE EXATAMENTE ao .feature.
6. Use SOMENTE as dependências listadas em "Dependências disponíveis".
7. Retorne o arquivo COMPLETO e corrigido — código puro {language}, SEM blocos markdown, SEM ```.
8. CRITICAL: O código corrigido DEVE ser em {language}. NÃO mude para outra linguagem.
"""

        # Usa system prompt adaptado à linguagem
        from langchain_core.messages import HumanMessage, SystemMessage
        
        raw_response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt),
        ])
        
        raw = raw_response.content if hasattr(raw_response, "content") else str(raw_response)
        log.debug(f"  🔍 RAW LLM response (primeiros 500 chars): {raw[:500]}")
        corrected = extract_code(raw)

        # Sanidade: se muito menor que o original OU vazio, tenta uma segunda chamada mais direta
        if not corrected or len(corrected) < len(current_code) * 0.4:
            if not corrected:
                log.warning("  ⚠️  Correção retornou vazio (LLM gerou texto ao invés de código)")
            else:
                log.warning(
                    f"  ⚠️  Correção suspeita ({len(corrected)} chars vs {len(current_code)} original)"
                )
            log.warning("  🔄 Tentando correção forçada...")
            corrected = self._force_full_correction(current_code, error_log, ext_lang, language)

        if not corrected or not corrected.strip():
            log.warning("  ⚠️  CorrectionAgent retornou código vazio — raising para o pipeline lidar.")
            raise ValueError("CorrectionAgent não conseguiu produzir código válido")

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
- Respond with pure {language} source code ONLY
- NO explanations, NO markdown, NO ``` delimiters
- NO Portuguese text
- CRITICAL: The code MUST be in {language} - DO NOT switch to any other language

Start your response with the first {language} statement (import/require/package/etc):
"""
        
        # Usa system prompt adaptado à linguagem
        from langchain_core.messages import HumanMessage, SystemMessage
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(language=language)
        
        raw_response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt),
        ])
        
        raw = raw_response.content if hasattr(raw_response, "content") else str(raw_response)
        log.debug(f"  🔍 RAW force_correction response (primeiros 500 chars): {raw[:500]}")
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

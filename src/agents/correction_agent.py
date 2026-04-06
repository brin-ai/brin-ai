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

_SYSTEM_PROMPT = """\
You are an expert in correcting BDD test code with Cucumber.

Your role is to fix step definition files that failed during Docker execution.
You receive:
1. The code that failed
2. Complete error log and structured analysis
3. COMPLETE history of errors from previous attempts
4. Execution plan with project context

## ABSOLUTELY critical rules:
1. RETURN THE COMPLETE FILE — not just the fixed snippet, not just the diff.
2. If error is "Cannot find module X": REMOVE the import and use available alternative.
3. If TypeScript/syntax error: fix while maintaining all step logic.
4. If undefined step: verify pattern EXACTLY MATCHES the .feature file.
5. If using BeforeAll or AfterAll: MUST import from '@cucumber/cucumber'.
6. Use ONLY modules/gems/packages from available dependencies.
7. DO NOT repeat errors from previous attempts.
8. Respond ONLY with the complete corrected code — no markdown blocks, no explanations.

IMPORTANT: Your response must be valid source code ONLY. No Portuguese text, no explanations."""

_DIFF_SYSTEM_PROMPT = """\
You are an expert in analyzing code errors and generating precise fix patches.

Your role is to analyze failed code and generate MINIMAL, SURGICAL corrections as structured diffs.

You receive:
1. The code that failed
2. Complete error log and structured analysis
3. History of errors from previous attempts
4. Execution plan with project context

## Your task:
Analyze the error and generate a JSON array of diff objects. Each diff represents ONE specific change needed.

## Diff format:
```json
[
  {
    "operation": "replace|insert|delete|append",
    "old_code": "code to replace or delete (null for insert/append)",
    "new_code": "new code (null for delete)",
    "reason": "brief explanation why this change fixes the error",
    "context_before": "optional: code line that comes before (for better matching)",
    "context_after": "optional: code line that comes after (for better matching)"
  }
]
```

## Critical rules:
1. Generate MINIMAL changes — only fix what's broken
2. For "Cannot find module X": DELETE the import line
3. For TypeScript errors: REPLACE only the problematic line/block
4. For undefined steps: CHECK pattern matches feature file first, then fix if needed
5. Each diff should be INDEPENDENT and PRECISE
6. Include context_before/after if the code section appears multiple times
7. DO NOT include explanations outside the JSON
8. Respond with VALID JSON ONLY — no markdown, no extra text

Example response:
```json
[
  {
    "operation": "replace",
    "old_code": "import axios from 'axios-mock';",
    "new_code": "import axios from 'axios';",
    "reason": "Module 'axios-mock' does not exist, using 'axios' instead",
    "context_before": null,
    "context_after": null
  }
]
```"""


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
        super().__init__(
            llm, 
            tools=[], 
            system_prompt=_SYSTEM_PROMPT, 
            timeout_seconds=timeout_seconds,
            use_memory=use_memory  # NOVO: Habilita memória por padrão
        )
        self.use_diffs = use_diffs
        self._diff_llm = None  # LLM separada para modo diff (com system prompt diferente)

    def analyze_and_diff(
        self,
        plan: ExecutionPlan,
        current_code: str,
        error_log: str,
        error_history: ErrorHistory,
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
        
        ext_lang = _EXT_LANG.get(plan.file_extension, "")
        steps_list = "\n".join(f"  - {s}" for s in plan.steps_to_implement)
        error_struct = analysis.format_for_prompt()
        
        # NOVO: Usa resumo deduplica do (mais eficiente)
        history_ctx = error_history.format_deduplicated_summary(max_chars=1000)
        
        plan_summary = "\n".join([
            f"## Repositório: {plan.repository} | Cenário: \"{plan.scenario_name}\"",
            plan.lang_context,
            plan.deps_context,
        ])
        
        prompt = f"""\
{plan_summary}

## Steps implementados (padrões do .feature):
{steps_list}

---

## Código atual que falhou:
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

---

## Tarefa:
Analise o erro e gere um array JSON com os diffs necessários para corrigir.
Cada diff deve ser MÍNIMO e CIRÚRGICO — apenas a mudança específica que resolve o erro.

Regras:
1. Para módulo inexistente: DELETE o import
2. Para erro de TypeScript: REPLACE apenas a linha/bloco problemático
3. Para step indefinido: verificar se pattern está correto antes de mudar
4. NÃO repita erros das tentativas anteriores
5. Use SOMENTE dependências disponíveis

Responda APENAS com o JSON array de diffs, sem markdown, sem explicações extras.
"""
        
        # Usa LLM com system prompt específico para diffs
        from langchain_core.messages import HumanMessage, SystemMessage
        
        raw = self.llm.invoke([
            SystemMessage(content=_DIFF_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])
        
        response_text = raw.content if hasattr(raw, "content") else str(raw)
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
            raise ValueError(f"Não foi possível gerar diffs válidos: {e}")
    
    def _parse_diffs_from_response(self, response: str) -> List[CodeDiff]:
        """
        Parse da resposta LLM para extrair lista de CodeDiff.
        
        Trata casos onde o LLM retorna JSON dentro de markdown ou com texto extra.
        """
        # Remove markdown code blocks se houver
        response = re.sub(r"```json\s*", "", response)
        response = re.sub(r"```\s*", "", response)
        response = response.strip()
        
        # Tenta encontrar o JSON array
        # Pode estar no meio de texto explicativo
        json_match = re.search(r'\[\s*\{.*?\}\s*\]', response, re.DOTALL)
        if json_match:
            response = json_match.group(0)
        
        try:
            diffs_data = json.loads(response)
        except json.JSONDecodeError as e:
            # Tenta limpar caracteres problemáticos
            cleaned = response.replace("\n", " ").replace("\t", " ")
            # Remove possíveis trailing commas
            cleaned = re.sub(r',\s*([}\]])', r'\1', cleaned)
            try:
                diffs_data = json.loads(cleaned)
            except json.JSONDecodeError:
                raise ValueError(f"Resposta não é JSON válido: {e}")
        
        if not isinstance(diffs_data, list):
            raise ValueError("Resposta JSON deve ser um array")
        
        # Converte para CodeDiff objects
        diffs = []
        for item in diffs_data:
            try:
                operation = DiffOperation(item.get("operation", "replace"))
                diff = CodeDiff(
                    operation=operation,
                    old_code=item.get("old_code"),
                    new_code=item.get("new_code"),
                    reason=item.get("reason", ""),
                    context_before=item.get("context_before"),
                    context_after=item.get("context_after"),
                    line_number=item.get("line_number"),
                )
                diff.validate()
                diffs.append(diff)
            except Exception as e:
                log.warning(f"  ⚠️  Diff inválido ignorado: {e} | Item: {item}")
                continue
        
        if not diffs:
            raise ValueError("Nenhum diff válido gerado")
        
        return diffs

    def correct(
        self,
        plan: ExecutionPlan,
        current_code: str,
        error_log: str,
        error_history: ErrorHistory,
    ) -> str:
        """
        Corrige o código com base no erro atual e no histórico completo.

        Args:
            plan:          ExecutionPlan com contexto do projeto
            current_code:  Código que falhou (gerado na tentativa atual)
            error_log:     Log completo do Docker da tentativa atual
            error_history: Histórico COMPLETO de todas as tentativas anteriores

        Returns:
            Código corrigido (arquivo completo)
        """
        log.info(f"  🔧 CorrectionAgent: corrigindo (tentativa {error_history.attempt_count + 1})...")

        # Análise estruturada do erro atual
        analysis = ErrorAnalysis(error_log)
        log.info(f"  🔎 Categoria do erro: {analysis.primary_category or 'desconhecida'}")
        if analysis.missing_modules:
            log.info(f"  🚫 Módulos inválidos: {analysis.missing_modules}")

        ext_lang     = _EXT_LANG.get(plan.file_extension, "")
        steps_list   = "\n".join(f"  - {s}" for s in plan.steps_to_implement)
        error_struct = analysis.format_for_prompt()
        history_ctx  = error_history.format_for_prompt(max_log_chars=1500)

        # Contexto resumido do plano (sem repetir tudo)
        plan_summary = "\n".join([
            f"## Repositório: {plan.repository} | Cenário: \"{plan.scenario_name}\"",
            plan.lang_context,
            plan.deps_context,
        ])

        prompt = f"""\
{plan_summary}

## Steps que devem estar implementados (padrões EXATOS do .feature):
{steps_list}

---

## Código que falhou (tentativa atual):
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

---

## Instruções para correção:
1. Analise o erro estruturado acima e o histórico de tentativas.
2. NÃO repita os mesmos erros das tentativas anteriores.
3. Se o erro for módulo inexistente: REMOVA o import completamente.
4. Se for erro de TypeScript: corrija a tipagem mantendo a lógica dos steps.
5. Se for step indefinido: verifique que o padrão CORRESPONDE EXATAMENTE ao .feature.
6. Se usar BeforeAll ou AfterAll: importe-os de '@cucumber/cucumber'.
7. Use SOMENTE as dependências listadas em "Dependências disponíveis".
8. Retorne o arquivo COMPLETO e corrigido — código puro, SEM blocos markdown, SEM ```.
"""

        raw       = self.invoke({"input": prompt})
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
            corrected = self._force_full_correction(current_code, error_log, ext_lang)

        if not corrected or not corrected.strip():
            log.warning("  ⚠️  CorrectionAgent retornou código vazio — raising para o pipeline lidar.")
            raise ValueError("CorrectionAgent não conseguiu produzir código válido")

        log.info(f"  📄 Código corrigido: {len(corrected.splitlines())} linhas / {len(corrected)} chars")
        return corrected

    def _force_full_correction(self, current_code: str, error_log: str, ext_lang: str) -> str:
        """Prompt mínimo e direto — pede o arquivo completo de forma inequívoca."""
        error_summary = "\n".join(
            line for line in error_log.splitlines()
            if any(kw in line.lower() for kw in ("error", "fail", "not defined", "cannot find"))
        )[-1500:]

        prompt = f"""\
The code below failed with this error:
---ERROR---
{error_summary}
---END OF ERROR---

FAILING CODE:
```{ext_lang}
{current_code[:6000]}
```

TASK: Rewrite the COMPLETE and FUNCTIONAL file with the correction applied.
Requirements:
- Output the FULL file with ALL step definitions
- Fix the error while maintaining all logic
- Respond with pure source code ONLY
- NO explanations, NO markdown, NO ``` delimiters
- NO Portuguese text

Start your response with the first import statement:
"""
        raw = self.invoke({"input": prompt})
        log.debug(f"  🔍 RAW force_correction response (primeiros 500 chars): {raw[:500]}")
        extracted = extract_code(raw)
        log.debug(f"  📤 Extracted code: {len(extracted)} chars, {len(extracted.splitlines())} linhas")
        
        # Validação: o código deve ter pelo menos alguns imports/declarações
        if extracted and len(extracted) > 50:
            has_code_keywords = any(kw in extracted for kw in ["import", "const", "let", "function", "Given", "When", "Then", "class", "def", "require"])
            if not has_code_keywords:
                log.error(f"  ❌ Código extraído não contém keywords válidos: {extracted[:200]}")
                return ""
        
        return extracted

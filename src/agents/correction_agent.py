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

from typing import Any

from src.agents.base_agent import BaseAgent
from src.agents.planning_agent import ExecutionPlan
from src.core.error_analysis import ErrorAnalysis, ErrorHistory
from src.utils.code_extractor import extract_code
from src.utils.logger import log


_EXT_LANG = {".ts": "typescript", ".js": "javascript", ".java": "java", ".rb": "ruby"}

_SYSTEM_PROMPT = """\
Você é um especialista em correção de código de testes BDD com Cucumber.

Seu papel é corrigir arquivos de step definitions que falharam ao executar em Docker.
Você recebe:
1. O código que falhou
2. O log de erro completo e análise estruturada
3. O histórico COMPLETO de erros de tentativas anteriores
4. O plano de execução com contexto do projeto

## Regras ABSOLUTAMENTE críticas:
1. RETORNE O ARQUIVO COMPLETO — não apenas o trecho corrigido, não apenas o diff.
2. Se o erro for "Cannot find module X": REMOVA o import e use alternativa disponível.
3. Se for erro de sintaxe/TypeScript: corrija mantendo toda a lógica dos steps.
4. Se for step indefinido: verifique que o padrão CORRESPONDE EXATAMENTE ao .feature.
5. Se usar BeforeAll ou AfterAll: importe OBRIGATORIAMENTE de '@cucumber/cucumber'.
6. Use SOMENTE módulos/gems/pacotes das dependências disponíveis.
7. NÃO repita erros que já ocorreram em tentativas anteriores.
8. Responda APENAS com o código corrigido completo — sem blocos markdown, sem explicações."""


class CorrectionAgent(BaseAgent):
    """
    Agente de correção e revisão de qualidade.

    Usa o histórico completo de erros para aprender com tentativas anteriores
    e evitar ciclos de correção que não avançam.
    """

    def __init__(self, llm: Any):
        super().__init__(llm, tools=[], system_prompt=_SYSTEM_PROMPT)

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
        corrected = extract_code(raw)

        # Sanidade: se muito menor que o original, tenta uma segunda chamada mais direta
        if corrected and len(corrected) < len(current_code) * 0.4:
            log.warning(
                f"  ⚠️  Correção suspeita ({len(corrected)} chars vs {len(current_code)} original) "
                f"— tentando correção forçada."
            )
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
O código abaixo falhou com o seguinte erro:
---ERRO---
{error_summary}
---FIM DO ERRO---

CÓDIGO COM FALHA:
{current_code[:6000]}

TAREFA: Reescreva o arquivo COMPLETO e FUNCIONAL com a correção aplicada.
Responda SOMENTE com o código puro — sem explicações, sem markdown, sem ```.
"""
        raw = self.invoke({"input": prompt})
        return extract_code(raw)

"""
StepsAgent — Geração de step definitions a partir do ExecutionPlan.

Estratégia de Response Prefilling:
1. Pede ao LLM apenas imports/globals (call simples)
2. Constrói o prefill = imports_result + primeira assinatura de step (não fechada)
3. Usa a LLM com AIMessage para primar a resposta — o modelo CONTINUA o arquivo
   já tendo os patterns de step preenchidos deterministicamente
4. Monta o arquivo final: prefill + resposta do modelo

Isso garante que os step patterns NUNCA são alterados pelo modelo local.

NOVO: Suporta apply_correction() para aplicar diffs cirúrgicos do CorrectionAgent.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.base_agent import BaseAgent
from src.agents.planning_agent import ExecutionPlan
from src.core.diff_system import CodeDiff, DiffApplicator
from src.core.error_analysis import ErrorHistory
from src.core.language_validators import validate_code, ValidationSeverity
from src.utils.code_extractor import extract_code
from src.utils.logger import log


# ═══════════════════════════════════════════════════════════════════
# System prompts por linguagem
# ═══════════════════════════════════════════════════════════════════

_SYSTEM_PROMPTS = {
    "nodejs_ts": (
        "You are a TypeScript/Cucumber BDD expert. "
        "When asked to complete code, output ONLY the continuation — no markdown, no explanation. "
        "Use axios or supertest for HTTP. Use chai or assert for assertions. "
        "CRITICAL: NEVER use 'return \"pending\"' or placeholder comments. "
        "Every step MUST have real, executable implementation. "
        "NO Portuguese text in your responses."
    ),
    "nodejs_js": (
        "You are a JavaScript/Cucumber BDD expert. "
        "When asked to complete code, output ONLY the continuation — no markdown, no explanation. "
        "Use axios or supertest for HTTP. "
        "CRITICAL: NEVER use 'return \"pending\"' or placeholder comments. "
        "Every step MUST have real, executable implementation. "
        "NO Portuguese text in your responses."
    ),
    "java": (
        "You are a JAVA Cucumber-JVM expert. Generate JAVA code ONLY. "
        "CRITICAL RULES:\n"
        "1. Use JAVA syntax: public void methodName() throws Exception { }\n"
        "2. Use JAVA imports: import io.cucumber.java.en.*;\n"
        "3. Use JAVA annotations: @Given, @When, @Then\n"
        "4. NO TypeScript/JavaScript syntax (no 'import {', no 'const', no '=>')\n"
        "5. NO 'return \"pending\"' - implement real logic\n"
        "6. Use RestAssured for HTTP, JUnit/AssertJ for assertions\n"
        "7. Respond with pure JAVA code only. NO markdown, NO explanations.\n"
        "NO Portuguese text."
    ),
    "ruby": (
        "You are a Ruby/Cucumber expert. Generate Ruby code ONLY. "
        "CRITICAL RULES:\n"
        "1. Use Ruby syntax: Given('pattern') do |param| ... end\n"
        "2. Use Ruby requires: require 'cucumber'\n"
        "3. NO TypeScript/JavaScript syntax (no 'import', no 'const')\n"
        "4. NO 'pending' - implement real logic\n"
        "5. Use Capybara for UI, HTTParty/Faraday for HTTP, RSpec for assertions\n"
        "6. Respond with pure Ruby code only. NO markdown, NO explanations.\n"
        "NO Portuguese text."
    ),
}


# ═══════════════════════════════════════════════════════════════════
# Helpers de step parsing
# ═══════════════════════════════════════════════════════════════════

def _step_keyword(step_text: str) -> str:
    m = re.match(r"^(Given|When|Then|And|But)\s+", step_text, re.IGNORECASE)
    return m.group(1).capitalize() if m else "Given"


def _strip_keyword(step_text: str) -> str:
    return re.sub(r"^(Given|When|Then|And|But)\s+", "", step_text, flags=re.IGNORECASE).strip()


def _has_docstring(step_text: str, feature_content: str) -> bool:
    pattern = _strip_keyword(step_text)
    lines = feature_content.splitlines()
    for i, line in enumerate(lines):
        if pattern.strip() in line:
            if i + 1 < len(lines) and lines[i + 1].strip().startswith('"""'):
                return True
    return False


def _ts_quote(text: str) -> str:
    """Escapa aspas simples para uso em strings TypeScript."""
    return text.replace("'", "\\'")


def _get_system_prompt(plan: ExecutionPlan) -> str:
    lang = plan.language.lower()
    if lang in ("nodejs", "node", "javascript", "typescript"):
        return _SYSTEM_PROMPTS["nodejs_ts" if plan.project_info.is_typescript else "nodejs_js"]
    if lang == "java":
        return _SYSTEM_PROMPTS["java"]
    if lang == "ruby":
        return _SYSTEM_PROMPTS["ruby"]
    return _SYSTEM_PROMPTS["nodejs_ts"]


# ═══════════════════════════════════════════════════════════════════
# Skeleton builders (para Java/Ruby fallback)
# ═══════════════════════════════════════════════════════════════════

def _build_skeleton(steps: List[str], plan: ExecutionPlan, lang: str) -> str:
    if lang == "java":
        method_blocks = []
        for i, step in enumerate(steps):
            kw = _step_keyword(step)
            pattern = _strip_keyword(step)
            has_doc = _has_docstring(step, plan.feature_content)
            param = "String docString" if has_doc else ""
            method_blocks.append(
                f'    @{kw}("{pattern}")\n'
                f"    public void step{i+1}({param}) throws Exception {{\n"
                f"        // TODO\n    }}"
            )
        return (
            "package stepdefinitions;\nimport io.cucumber.java.en.*;\n\n"
            "public class StepDefinitions {\n\n"
            + "\n\n".join(method_blocks) + "\n}"
        )
    if lang == "ruby":
        blocks = []
        for step in steps:
            kw = _step_keyword(step)
            pattern = _strip_keyword(step)
            blocks.append(f"{kw}('{pattern}') do\n  # TODO\nend")
        return "require 'cucumber'\n\n" + "\n\n".join(blocks)
    return ""


# ═══════════════════════════════════════════════════════════════════
# Prefill builder (TypeScript / JavaScript)
# ═══════════════════════════════════════════════════════════════════

def _build_prefill(
    steps: List[str],
    plan: ExecutionPlan,
    imports_block: str,
    is_ts: bool,
) -> str:
    """
    Constrói o prefill para a resposta do modelo.
    Inclui imports + todas as assinaturas de step (exceto o corpo do primeiro).
    O modelo continua a partir do corpo do primeiro step.
    """
    keywords_used = {_step_keyword(s) for s in steps}
    kw_import = ", ".join(sorted(keywords_used))

    if is_ts:
        import_line = f"import {{ {kw_import} }} from '@cucumber/cucumber';"
    else:
        import_line = f"const {{ {kw_import} }} = require('@cucumber/cucumber');"

    # Imports extras (sem duplicar o cucumber)
    extra = "\n".join(
        l for l in imports_block.splitlines()
        if "@cucumber/cucumber" not in l and "require('@cucumber" not in l
        and l.strip()
    )

    header = import_line + ("\n" + extra if extra else "") + "\n"

    # Primeira assinatura de step (aberta — o modelo preenche o corpo)
    first = steps[0]
    kw1 = _step_keyword(first)
    pat1 = _strip_keyword(first)
    has_doc1 = _has_docstring(first, plan.feature_content)
    params1 = "docString: string" if (is_ts and has_doc1) else ("docString" if has_doc1 else "")

    prefill = header + f"\n{kw1}('{_ts_quote(pat1)}', async ({params1}) => {{"

    return prefill


def _build_remaining_signatures(
    steps: List[str],
    plan: ExecutionPlan,
    is_ts: bool,
) -> str:
    """Gera as assinaturas dos steps 2+ para injetar no fim do prefill se necessário."""
    parts = []
    for step in steps[1:]:
        kw = _step_keyword(step)
        pat = _strip_keyword(step)
        has_doc = _has_docstring(step, plan.feature_content)
        params = "docString: string" if (is_ts and has_doc) else ("docString" if has_doc else "")
        parts.append(f"\n{kw}('{_ts_quote(pat)}', async ({params}) => {{")
    return "".join(parts)


def _truncate_after_last_complete_step(
    code: str, steps: List[str], feature_content: str
) -> str:
    """
    Trunca o código após o último step completo para evitar repetições.
    Encontra o último `});` que fecha o último step esperado e corta ali.
    """
    # Pattern do último step (sem keyword, escapado para regex)
    last_pattern = re.escape(_strip_keyword(steps[-1]))

    # Encontra a posição do último step signature no código
    last_step_match = None
    for m in re.finditer(last_pattern, code):
        last_step_match = m

    if not last_step_match:
        return code

    # A partir da posição do último step, encontra o próximo `});` ou `});`
    tail = code[last_step_match.start():]
    close_m = re.search(r"\}\s*\)\s*;", tail)
    if close_m:
        cut_pos = last_step_match.start() + close_m.end()
        return code[:cut_pos].strip() + "\n"

    return code


# ═══════════════════════════════════════════════════════════════════
# StepsAgent
# ═══════════════════════════════════════════════════════════════════

class StepsAgent(BaseAgent):
    """
    Agente gerador de step definitions com Response Prefilling.

    O agente usa a LLM diretamente (self.llm) com uma AIMessage de prefill
    para forçar o modelo a continuar o arquivo a partir dos step signatures
    já escritos deterministicamente. Isso garante que os patterns NUNCA
    são alterados pelo modelo local.

    O BaseAgent / create_agent ainda é usado para o CorrectionAgent.
    """

    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None):
        super().__init__(llm, tools=[], system_prompt="", timeout_seconds=timeout_seconds)

    def _rebuild_agent(self, system_prompt: str) -> None:
        self.system_prompt = system_prompt
        from langchain.agents import create_agent
        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=system_prompt,
        )

    def generate(self, plan: ExecutionPlan, error_history: ErrorHistory | None = None) -> str:
        """
        Gera o arquivo completo de step definitions via response prefilling.

        1. Chama o LLM para obter imports/globals (call simples)
        2. Constrói prefill = import_line + globals + primeira assinatura aberta
        3. Usa llm.invoke([System, Human, AIMessage(prefill)]) para primar
        4. Modelo preenche todos os corpos + assinaturas restantes
        5. File final = prefill + model continuation
        """
        log.info(f"  ✍️  StepsAgent: gerando ({len(plan.steps_to_implement)} steps)...")

        system_prompt = _get_system_prompt(plan)
        self._rebuild_agent(system_prompt)

        lang = plan.language.lower()
        is_ts = plan.project_info.is_typescript if hasattr(plan.project_info, "is_typescript") else True
        
        # Histórico de erros: usa summary completo para regeneração, hints para primeira tentativa
        hints_section = ""
        if error_history and error_history.attempt_count > 0:
            # Regeneração: mostra histórico completo deduplicado
            hints_section = "\n## ⚠️ Erros das Tentativas Anteriores (EVITE REPETI-LOS!):\n"
            hints_section += error_history.format_deduplicated_summary()
            hints_section += "\n\n**IMPORTANTE:** Corrija TODOS os erros listados acima. Não repita os mesmos erros!\n"
        
        feature_summary = plan.feature_content[:2000]

        # ── Java: Response Prefilling com class header + primeira anotação ──
        if lang == "java":
            class_name = plan.target_file.rsplit("/", 1)[-1].replace(".java", "") if plan.target_file else "StepDefinitions"
            keywords_used = {_step_keyword(s) for s in plan.steps_to_implement}
            imports_str = "\n".join(f"import io.cucumber.java.en.{kw};" for kw in sorted(keywords_used))
            first_step = plan.steps_to_implement[0]
            first_kw = _step_keyword(first_step)
            first_pat = _strip_keyword(first_step).replace('"', '\\"')
            first_has_doc = _has_docstring(first_step, plan.feature_content)
            first_param = "String docString" if first_has_doc else ""

            java_prefill = (
                f"package stepdefinitions;\n\n{imports_str}\n\n"
                f"public class {class_name} {{\n\n"
                f"    @{first_kw}(\"{first_pat}\")\n"
                f"    public void step1({first_param}) throws Exception {{"
            )
            remaining_java = "\n".join(
                f"    @{_step_keyword(s)}(\"{_strip_keyword(s).replace(chr(34), chr(92)+chr(34))}\")\n"
                f"    public void step{i+2}({'String docString' if _has_docstring(s, plan.feature_content) else ''}) throws Exception {{"
                for i, s in enumerate(plan.steps_to_implement[1:])
            )
            remaining_hint = (
                f"\nAfter completing step 1's body, continue with these remaining methods:\n{remaining_java}"
                if remaining_java else ""
            )

            continuation_resp = self.llm.invoke([
                SystemMessage(content=_SYSTEM_PROMPTS["java"]),
                HumanMessage(content=(
                    f"Feature:\n```gherkin\n{feature_summary}\n```\n\n"
                    f"{plan.deps_context}\n{hints_section}\n"
                    f"Complete all {len(plan.steps_to_implement)} step methods with real implementation."
                    f"{remaining_hint}"
                )),
                AIMessage(content=java_prefill),
            ])
            continuation = (
                continuation_resp.content
                if hasattr(continuation_resp, "content") else str(continuation_resp)
            )
            
            # Limpa markdown que o LLM possa ter adicionado
            continuation = extract_code(continuation)
            continuation = re.sub(r"```[\w]*\n?", "", continuation).strip()
            
            generated = java_prefill + continuation
            
            # Garante que a classe está fechada
            if not re.search(r"\}\s*$", generated.strip()):
                generated = generated.rstrip() + "\n}\n"
            
            # VALIDAÇÃO: Detecta se gerou código na linguagem errada
            if "import {" in generated or "from '@cucumber" in generated or "const {" in generated:
                log.error("  ❌ ERRO: LLM gerou código TypeScript/JavaScript ao invés de Java!")
                log.warning("  🔄 Forçando regeneração com prompt mais explícito...")
                
                # Segunda tentativa com prompt MUITO mais explícito
                continuation_resp = self.llm.invoke([
                    SystemMessage(content=(
                        "You are a JAVA expert for Cucumber-JVM. "
                        "CRITICAL: You MUST generate JAVA code ONLY. "
                        "NO TypeScript, NO JavaScript, NO other languages. "
                        "Use: import io.cucumber.java.en.*; "
                        "Use: public void methodName() throws Exception { } "
                        "NO 'import { Given }' (that's TypeScript!). "
                        "NO 'const' (that's JavaScript!). "
                        "Only pure JAVA code."
                    )),
                    HumanMessage(content=(
                        f"Feature:\n```gherkin\n{feature_summary}\n```\n\n"
                        f"IMPORTANT: Generate JAVA code for Cucumber-JVM.\n"
                        f"Use annotations: @Given, @When, @Then\n"
                        f"Use: public void stepName() throws Exception {{ }}\n"
                        f"NO TypeScript/JavaScript syntax allowed!\n\n"
                        f"Complete these {len(plan.steps_to_implement)} Java step methods with real implementation."
                        f"{remaining_hint}"
                    )),
                    AIMessage(content=java_prefill),
                ])
                continuation = extract_code(continuation_resp.content if hasattr(continuation_resp, "content") else str(continuation_resp))
                continuation = re.sub(r"```[\w]*\n?", "", continuation).strip()
                generated = java_prefill + continuation
                if not re.search(r"\}\s*$", generated.strip()):
                    generated = generated.rstrip() + "\n}\n"
            
            log.info(f"  📄 Código Java gerado: {len(generated.splitlines())} linhas")
            
            # VALIDAÇÃO FINAL
            validation_result = validate_code(generated, "java")
            if not validation_result["valid"]:
                log.error(f"  ❌ Validação: {validation_result['summary']}")
                for issue in [i for i in validation_result["issues"] if i.severity == ValidationSeverity.ERROR]:
                    log.error(f"     • L{issue.line}: {issue.message}")
            else:
                log.info(f"  ✅ Código Java validado")
            
            return generated

        # ── Ruby: prompt único (Ruby tem sintaxe simples, funciona bem) ──
        if lang == "ruby":
            skeleton = _build_skeleton(plan.steps_to_implement, plan, lang)
            raw = self.invoke({"input": (
                f"Complete this skeleton with real implementation:\n{skeleton}\n\n"
                f"Feature:\n```gherkin\n{feature_summary}\n```\n"
                f"{plan.deps_context}\n{hints_section}\n\nOutput: complete file, no markdown."
            )})
            generated = extract_code(raw)
            
            # Limpa markdown residual
            generated = re.sub(r"```[\w]*\n?", "", generated).strip()
            
            # VALIDAÇÃO: Detecta se gerou código na linguagem errada
            if "import {" in generated or "from '@cucumber" in generated or "const " in generated or "function " in generated:
                log.error("  ❌ ERRO: LLM gerou código TypeScript/JavaScript ao invés de Ruby!")
                log.warning("  🔄 Forçando regeneração com prompt mais explícito...")
                
                # Segunda tentativa com prompt MUITO mais explícito
                raw = self.invoke({"input": (
                    f"IMPORTANT: Generate RUBY code ONLY for Cucumber.\n"
                    f"Use Ruby syntax: Given('pattern') do |param| ... end\n"
                    f"Use: require 'cucumber'\n"
                    f"NO TypeScript (no 'import {{'), NO JavaScript (no 'const')!\n\n"
                    f"Complete this Ruby skeleton:\n{skeleton}\n\n"
                    f"Feature:\n```gherkin\n{feature_summary}\n```\n"
                    f"{plan.deps_context}\n{hints_section}\n\nOutput: complete Ruby file only."
                )})
                generated = extract_code(raw)
                generated = re.sub(r"```[\w]*\n?", "", generated).strip()
            
            log.info(f"  📄 Código Ruby gerado: {len(generated.splitlines())} linhas")
            
            # VALIDAÇÃO FINAL
            validation_result = validate_code(generated, "ruby")
            if not validation_result["valid"]:
                log.error(f"  ❌ Validação: {validation_result['summary']}")
                for issue in [i for i in validation_result["issues"] if i.severity == ValidationSeverity.ERROR]:
                    log.error(f"     • L{issue.line}: {issue.message}")
            else:
                log.info(f"  ✅ Código Ruby validado")
            
            return generated

        # ── Node.js (TS/JS): Response Prefilling ─────────────────────

        # Passo 1: Pede apenas imports e globals
        steps_patterns = "\n".join(
            f"  {i+1}. [{_step_keyword(s)}] '{_strip_keyword(s)}'"
            for i, s in enumerate(plan.steps_to_implement)
        )
        imports_resp = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=(
                f"Feature:\n```gherkin\n{feature_summary}\n```\n\n"
                f"{plan.lang_context}\n{plan.deps_context}\n{hints_section}\n"
                f"Steps to implement:\n{steps_patterns}\n\n"
                f"Strategy: {plan.strategy}\n\n"
                "Output ONLY the TypeScript import lines and global variable declarations "
                "needed for these steps. No step functions, no markdown."
            )),
        ])
        imports_block = extract_code(
            imports_resp.content if hasattr(imports_resp, "content") else str(imports_resp)
        ).strip()
        log.info(f"  📦 Imports detectados: {len(imports_block.splitlines())} linhas")

        # Passo 2: Constrói o prefill com imports + primeira assinatura aberta
        prefill = _build_prefill(plan.steps_to_implement, plan, imports_block, is_ts)

        # Cria a lista de patterns restantes para guiar o modelo
        remaining = _build_remaining_signatures(plan.steps_to_implement, plan, is_ts)
        remaining_hint = (
            f"\nAfter completing step 1, continue with exactly these step signatures "
            f"(fill in their bodies):{remaining}"
            if remaining else ""
        )

        # Passo 3: Chama o LLM com o prefill como AIMessage
        continuation_resp = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=(
                f"Feature:\n```gherkin\n{feature_summary}\n```\n\n"
                f"Strategy: {plan.strategy}\n"
                f"{hints_section}"
                f"Complete the TypeScript Cucumber step definitions file. "
                f"All {len(plan.steps_to_implement)} steps must be implemented with real logic.\n\n"
                f"⚠️ CRITICAL RULES:\n"
                f"- NEVER use 'return \"pending\"' or placeholder comments\n"
                f"- Every step MUST have real implementation (HTTP calls, assertions, etc)\n"
                f"- Use available helpers: {plan.project_knowledge.to_context_string() if plan.project_knowledge else 'supertest, chai'}\n"
                f"- Given steps: setup (create data, make requests)\n"
                f"- When steps: actions (API calls, button clicks)\n"
                f"- Then steps: assertions (expect().to.equal(), etc)\n"
                f"{remaining_hint}"
            )),
            AIMessage(content=prefill),  # Response prefill — modelo continua daqui
        ])
        continuation = (
            continuation_resp.content
            if hasattr(continuation_resp, "content")
            else str(continuation_resp)
        )

        # Monta o arquivo final
        generated = prefill + continuation

        # Limpa blocos markdown residuais se o modelo os adicionou
        generated = re.sub(r"```[\w]*\n?", "", generated).strip()

        # Trunca no último `});` completo que fecha o último step
        # Evita que o modelo repita steps após completar todos
        generated = _truncate_after_last_complete_step(
            generated, plan.steps_to_implement, plan.feature_content
        )
        
        # VALIDAÇÃO: Detecta se código tem 'return "pending"'
        if re.search(r"return\s+['\"]pending['\"]", generated, re.IGNORECASE):
            log.warning("  ⚠️  DETECTADO 'return pending' no código gerado!")
            # Remove todas as ocorrências
            generated = re.sub(
                r"return\s+['\"]pending['\"];?\s*\n?", 
                "// TODO: Implementar lógica\n", 
                generated, 
                flags=re.IGNORECASE
            )
            log.info("  🔧 'return pending' removidos automaticamente")

        lines = len(generated.splitlines())
        log.info(f"  📄 Arquivo final: {lines} linhas / {len(generated)} chars")
        
        # VALIDAÇÃO FINAL
        lang_name = "typescript" if lang == "typescript" else "javascript"
        validation_result = validate_code(generated, lang_name)
        if not validation_result["valid"]:
            log.error(f"  ❌ Validação: {validation_result['summary']}")
            for issue in [i for i in validation_result["issues"] if i.severity == ValidationSeverity.ERROR]:
                log.error(f"     • L{issue.line}: {issue.message}")
        else:
            log.info(f"  ✅ Código {lang_name} validado")

        if lines < 5:
            log.warning("  ⚠️  Arquivo muito curto — possível problema na geração.")

        return generated
    
    def apply_correction(
        self,
        plan: ExecutionPlan,
        current_code: str,
        diffs: List[CodeDiff],
        strict: bool = False,
    ) -> str:
        """
        Aplica lista de diffs (correções cirúrgicas) ao código atual.
        
        Este é o método OTIMIZADO que aplica apenas as mudanças necessárias
        ao invés de regenerar o arquivo completo.
        
        Args:
            plan: ExecutionPlan (para contexto de logging e linguagem)
            current_code: Código atual que precisa ser corrigido
            diffs: Lista de CodeDiff gerados pelo CorrectionAgent
            strict: Se True, falha se algum diff não puder ser aplicado
                   Se False, aplica os que conseguir e registra falhas
        
        Returns:
            Código corrigido com os diffs aplicados
            
        Raises:
            ValueError: Se nenhum diff puder ser aplicado ou se strict=True e houver falhas
        """
        log.info(f"  🔧 StepsAgent: aplicando {len(diffs)} correções...")
        
        # Detecta linguagem para validações específicas
        language = plan.language.lower()
        if language in ("nodejs", "node"):
            language = "typescript" if plan.project_info.is_typescript else "javascript"
        
        try:
            applicator = DiffApplicator(current_code, strict=strict, language=language)
            corrected_code = applicator.apply_all(diffs)
            
            summary = applicator.get_diff_summary()
            
            log.info(f"  ✅ Diffs aplicados: {summary['applied']}/{summary['total_diffs']}")
            
            if summary['failed'] > 0:
                log.warning(f"  ⚠️  {summary['failed']} diff(s) falharam:")
                for fail in summary['failed_reasons'][:3]:  # Mostra até 3
                    log.warning(f"    - {fail['reason'][:80]}")
            
            if not summary['code_changed']:
                log.warning("  ⚠️  Nenhuma mudança aplicada — código permanece igual")
                if strict:
                    raise ValueError("Nenhum diff foi aplicado com sucesso")
            
            lines_before = summary['original_lines']
            lines_after = summary['final_lines']
            lines_changed = abs(lines_after - lines_before)
            
            log.info(f"  📄 Código corrigido: {lines_after} linhas (Δ {'+' if lines_after > lines_before else ''}{lines_changed})")
            
            return corrected_code
            
        except Exception as e:
            log.error(f"  ❌ Erro ao aplicar diffs: {e}")
            
            # Em modo non-strict, se falhar completamente, retorna código original
            if not strict:
                log.warning("  🔄 Diffs falharam — retornando código original (sem mudanças)")
                return current_code
            
            raise ValueError(f"Falha ao aplicar correções: {e}")

"""
PlanningAgent — Analisa o snapshot e cria um plano de execução estruturado.

Responsabilidades:
- Ler e entender o contexto completo do projeto (feature, dependências, sistema)
- Detectar dinamicamente linguagem/versão/framework SEM hardcoding
- Identificar os steps a implementar e possíveis armadilhas
- Produzir um ExecutionPlan que guia StepsAgent e CorrectionAgent

O PlanningAgent NÃO gera código — apenas planeja.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.agents.base_agent import BaseAgent
from src.core.project_analyzer import ProjectKnowledge, analyze_project
from src.core.project_info import ProjectInfo, extract_scenario_steps, read_system_code_files
from src.utils.logger import log


# ═══════════════════════════════════════════════════════════════════
# ExecutionPlan — saída estruturada do PlanningAgent
# ═══════════════════════════════════════════════════════════════════

@dataclass
class ExecutionPlan:
    """
    Plano de execução produzido pelo PlanningAgent.
    Passado integralmente para StepsAgent e CorrectionAgent.
    """
    # Contexto do projeto (obrigatórios)
    repository:          str
    language:            str
    snapshot_path:       str
    target_file:         str
    file_extension:      str
    feature_content:     str
    scenario_name:       str

    # Informações dinâmicas detectadas (obrigatórios)
    project_info:        ProjectInfo

    # Listas e contextos (obrigatórios - não podem ter default antes dos opcionais)
    steps_to_implement:  List[str]
    lang_context:        str
    deps_context:        str
    system_code_summary: str
    build_file_summary:  str
    strategy:            str
    warnings:            List[str]
    docker_commands:     List[str]

    # Opcionais com default (devem vir DEPOIS dos obrigatórios)
    project_knowledge:   Optional[ProjectKnowledge] = None
    raw_snapshot:        Dict = field(default_factory=dict)
    rag_enabled:         bool = False  # NOVO: indica se RAG foi usado

    def to_prompt_context(self) -> str:
        """Serializa o plano para inclusão em prompts dos outros agentes."""
        parts = [
            f"## Repositório: {self.repository}",
            f"## Cenário alvo: \"{self.scenario_name}\"",
            f"## Arquivo alvo: {self.target_file}",
            "",
            self.lang_context,
            self.deps_context,
            self.build_file_summary,
        ]
        
        # Adiciona conhecimento do projeto (helpers, patterns)
        if self.project_knowledge:
            parts.append("")
            parts.append(self.project_knowledge.to_context_string(max_chars=2000))
        
        parts.extend([
            "",
            f"## Feature completa:\n```gherkin\n{self.feature_content}\n```",
            "",
            "## Steps a implementar (padrões EXATOS do .feature):",
            *[f"  - {s}" for s in self.steps_to_implement],
            "",
            f"## Estratégia de implementação:\n{self.strategy}",
        ])
        if self.warnings:
            parts.append("\n## ⚠️  Pontos de atenção:")
            parts.extend(f"  - {w}" for w in self.warnings)
        if self.system_code_summary and self.system_code_summary != "_Nenhum arquivo de sistema_":
            parts.append(f"\n## Arquivos do sistema (contexto de tipos/interfaces):\n{self.system_code_summary}")
        return "\n".join(parts)


# ═══════════════════════════════════════════════════════════════════
# PlanningAgent
# ═══════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = """You are a world-class BDD test architect specialized in project analysis and implementation planning.

MISSION: Analyze test project context and create actionable implementation strategy.

YOUR EXPERTISE:
- Deep understanding of Cucumber BDD patterns
- Multi-language proficiency (TypeScript, JavaScript, Ruby, Java)
- Project structure analysis
- Risk identification and mitigation
- Practical implementation guidance

YOUR TASK:
Analyze project snapshot and provide:
1. STRATEGY: Clear, actionable implementation approach
2. WARNINGS: Specific pitfalls and gotchas for this project

FOCUS ON:
- Available dependencies and how to use them
- Project-specific patterns and conventions
- Common errors to avoid
- Libraries and frameworks present

OUTPUT: Concise, practical guidance for code generation agent."""


class PlanningAgent(BaseAgent):
    """
    Agente de planejamento: analisa snapshot e produz ExecutionPlan.

    A maior parte do trabalho é determinístico (leitura de arquivos,
    detecção de dependências). O LLM é usado apenas para:
    - Identificar estratégia de implementação
    - Detectar possíveis armadilhas específicas do projeto
    """

    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None):
        super().__init__(llm, tools=[], system_prompt=_SYSTEM_PROMPT, timeout_seconds=timeout_seconds)

    def plan(self, snapshot: dict) -> ExecutionPlan:
        """
        Analisa o snapshot e retorna um ExecutionPlan completo.

        Fluxo:
        1. Detecta metadados do projeto (ProjectInfo) — determinístico
        2. Extrai steps, dependências, arquivos de sistema — determinístico
        3. Chama LLM para definir estratégia e detectar armadilhas — LLM
        4. Monta e retorna ExecutionPlan
        """
        repository        = snapshot.get("repository", "unknown")
        language          = snapshot.get("language", "nodejs")
        snapshot_path     = snapshot.get("snapshot_path", "")
        feature_content   = snapshot.get("feature_content", "")
        scenario_name     = snapshot.get("scenario_name", "")
        step_defs_files   = snapshot.get("step_definitions_files", [])
        system_code_files = snapshot.get("system_code_files", [])
        docker_commands   = snapshot.get("commands", [])

        log.info(f"  📐 PlanningAgent: analisando snapshot '{repository}'...")

        # 1. Detecção dinâmica do projeto
        info = ProjectInfo(language, snapshot_path)
        log.info(f"  🔍 {info.summary()}")
        
        # 1.5. Análise do projeto (helpers, utilities, patterns)
        try:
            project_knowledge = analyze_project(snapshot_path, repository, language)
            log.info(f"  📚 ProjectKnowledge: {len(project_knowledge.available_utilities)} utilities, "
                    f"HTTP={project_knowledge.http_client}, "
                    f"Assertions={project_knowledge.assertion_library}")
        except Exception as e:
            log.warning(f"  ⚠️  ProjectAnalyzer falhou: {e}")
            project_knowledge = None

        # 2. Arquivo alvo
        target_file = self._resolve_target_file(step_defs_files, snapshot_path, info)

        # 3. Steps a implementar
        steps = extract_scenario_steps(feature_content, scenario_name)
        log.info(f"  📋 {len(steps)} step(s) identificado(s)")

        # 4. Contexto formatado (determinístico)
        lang_context  = info.format_lang_context()
        deps_context  = info.format_deps_for_prompt()
        system_code   = read_system_code_files(system_code_files, info.file_extension, max_chars_per_file=2000)
        build_summary = self._format_build_summary(info)

        # 5. LLM: estratégia e avisos
        strategy, warnings = self._ask_llm_for_strategy(
            info=info,
            feature_content=feature_content,
            scenario_name=scenario_name,
            steps=steps,
            lang_context=lang_context,
            deps_context=deps_context,
            system_code=system_code,
            project_knowledge=project_knowledge,  # NOVO: passa conhecimento do projeto
        )

        plan = ExecutionPlan(
            repository=repository,
            language=language,
            snapshot_path=snapshot_path,
            target_file=target_file,
            file_extension=info.file_extension,
            project_info=info,
            project_knowledge=project_knowledge,  # NOVO: conhecimento do projeto
            feature_content=feature_content,
            scenario_name=scenario_name,
            steps_to_implement=steps,
            lang_context=lang_context,
            deps_context=deps_context,
            system_code_summary=system_code,
            build_file_summary=build_summary,
            strategy=strategy,
            warnings=warnings,
            docker_commands=docker_commands,
            raw_snapshot=snapshot,
        )

        log.info(f"  ✅ Plano criado | {len(steps)} steps | {len(warnings)} aviso(s)")
        return plan

    # ── helpers internos ─────────────────────────────────────────────────

    def _resolve_target_file(
        self, step_defs_files: List[dict], snapshot_path: str, info: ProjectInfo
    ) -> str:
        if step_defs_files:
            f = step_defs_files[0]
            if f.get("abs_path"):
                return f["abs_path"]
            return str(Path(snapshot_path) / f.get("path", f"steps{info.file_extension}"))
        return str(Path(snapshot_path) / f"steps{info.file_extension}")

    def _format_build_summary(self, info: ProjectInfo) -> str:
        if not info.build_file_content:
            return ""
        content = info.build_file_content[:2000]
        truncated = "..." if len(info.build_file_content) > 2000 else ""
        return f"## Arquivo de build ({info.build_file_name}):\n```\n{content}{truncated}\n```"

    def _ask_llm_for_strategy(
        self,
        info: ProjectInfo,
        feature_content: str,
        scenario_name: str,
        steps: List[str],
        lang_context: str,
        deps_context: str,
        system_code: str,
        project_knowledge: Optional[ProjectKnowledge] = None,
    ) -> tuple[str, List[str]]:
        """
        Usa o LLM para definir a estratégia de implementação e detectar armadilhas.
        Retorna (strategy, warnings).
        """
        steps_list = "\n".join(f"  - {s}" for s in steps)
        
        knowledge_section = ""
        if project_knowledge:
            knowledge_section = f"\n\n{project_knowledge.to_context_string(max_chars=1500)}\n"

        prompt = f"""\
Analyze this BDD scenario and provide implementation guidance.

{lang_context}

{deps_context}
{knowledge_section}
## Feature:
```gherkin
{feature_content[:1500]}{"..." if len(feature_content) > 1500 else ""}
```

## Target Scenario: "{scenario_name}"

## Steps to Implement:
{steps_list}

## Available System Files:
{system_code[:1000] if system_code != "_Nenhum arquivo de sistema_" else "None"}

---
TASK: Generate implementation strategy and identify potential issues.

OUTPUT FORMAT (JSON only, no markdown):
{{
  "strategy": "Clear implementation approach using available dependencies",
  "warnings": [
    "Specific warning 1",
    "Specific warning 2"
  ]
}}

REQUIREMENTS:
• Strategy: Concise, actionable guidance (1-2 sentences)
• Warnings: Specific to THIS project (imports, patterns, dependencies)
• JSON: Valid, no markdown blocks, no extra text
"""
        try:
            raw = self.invoke({"input": prompt})
            
            # Limpa markdown e extrai JSON
            import re as _re
            raw_clean = _re.sub(r"```(?:json)?\n?([\s\S]+?)```", r"\1", raw).strip()
            
            # Encontra objeto JSON
            m = _re.search(r'\{[\s\S]*\}', raw_clean)
            if not m:
                log.warning("  ⚠️  Nenhum JSON encontrado na resposta do PlanningAgent")
                raise ValueError("No JSON found in response")
            
            json_str = m.group(0)
            
            # Parse com validação robusta
            try:
                data = json.loads(json_str)
            except json.JSONDecodeError as e:
                log.warning(f"  ⚠️  JSON parse error: {e}, tentando corrigir...")
                
                # Fix 1: Replace single quotes with double quotes
                json_str = json_str.replace("'", '"')
                
                # Fix 2: Remove trailing commas
                json_str = _re.sub(r',\s*([}\]])', r'\1', json_str)
                
                try:
                    data = json.loads(json_str)
                    log.info("  ✓ JSON corrigido com sucesso")
                except json.JSONDecodeError as e2:
                    log.error(f"  ❌ JSON ainda inválido: {e2}")
                    log.debug(f"  JSON tentado: {json_str[:500]}")
                    raise ValueError(f"Invalid JSON after fixes: {e2}")
            
            # Extrai e valida campos
            strategy = data.get("strategy", "")
            warnings = data.get("warnings", [])
            
            if not strategy:
                log.warning("  ⚠️  Strategy vazia no JSON, usando fallback")
                raise ValueError("Empty strategy")
            
            # Garante que warnings é lista de strings
            if isinstance(warnings, list):
                warnings = [str(w).strip() for w in warnings if w]
            else:
                log.warning(f"  ⚠️  Warnings não é lista: {type(warnings)}")
                warnings = []
            
            log.info(f"  ✓ Strategy definida: {strategy[:60]}...")
            if warnings:
                log.info(f"  ⚠️  {len(warnings)} warning(s) identificado(s)")
            
            return strategy, warnings
            
        except Exception as e:
            log.warning(f"  ⚠️  PlanningAgent LLM falhou: {e}")
            log.debug(f"  Raw response: {raw[:300] if 'raw' in locals() else 'N/A'}")

        # Fallback determinístico
        strategy = (
            f"Gere um arquivo completo de step definitions {info.file_extension} "
            f"implementando todos os {len(steps)} steps do cenário '{scenario_name}'. "
            f"Use apenas as dependências listadas. Sem código placeholder."
        )
        return strategy, []

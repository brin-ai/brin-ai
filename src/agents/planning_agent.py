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
from src.agents.project_tools import (
    assertion_plan_tool,
    dependency_resolution_tool,
    extract_scenario_steps_tool,
    focal_context_tool,
    get_planning_tools,
)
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

_SYSTEM_PROMPT = """You are a BDD planning assistant.

The user message already contains all context.
Analyze it directly and return only valid JSON with:
- "strategy": concise implementation approach (1-2 sentences)
- "warnings": project-specific pitfalls (array of strings)

Never ask for more context. No markdown or extra prose."""


class PlanningAgent(BaseAgent):
    """
    Agente de planejamento: analisa snapshot e produz ExecutionPlan.

    A maior parte do trabalho é determinístico (leitura de arquivos,
    detecção de dependências). O LLM é usado apenas para:
    - Identificar estratégia de implementação
    - Detectar possíveis armadilhas específicas do projeto
    """

    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None):
        super().__init__(
            llm,
            tools=get_planning_tools(),
            system_prompt=_SYSTEM_PROMPT,
            timeout_seconds=timeout_seconds,
        )

    @staticmethod
    def _is_context_request_response(text: str) -> bool:
        """Detecta resposta de handshake/pedido de contexto ao invés de análise."""
        lower = (text or "").lower()
        patterns = [
            "i am ready to analyze",
            "ready to analyze",
            "next message",
            "please provide",
            "provide the project context",
            "context not received",
            "send the project details",
            "awaiting",
            "missing feature_content",
            "missing scenario_name",
            "no bdd scenario provided",
            "unable to determine focal context",
            "cannot analyze bdd scenario",
        ]
        return any(p in lower for p in patterns)

    def _invoke_planning_llm(self, prompt: str) -> str:
        """Invoca o LLM em modo chat direto para manter o prompt de planejamento íntegro."""
        from langchain_core.messages import HumanMessage, SystemMessage

        try:
            raw_response = self.llm.invoke([
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
        except Exception as exc:
            log.warning(f"  ⚠️  Chat direto do PlanningAgent falhou, usando fallback do BaseAgent: {exc}")
            return self.invoke_with_optional_tools(user_input=prompt, system_prompt=_SYSTEM_PROMPT)

        content = raw_response.content if hasattr(raw_response, "content") else str(raw_response)
        if content is None:
            return ""
        if isinstance(content, list):
            return "\n".join(str(part) for part in content)
        if not isinstance(content, str):
            return str(content)
        return content

    def _build_tool_insights(
        self,
        feature_content: str,
        scenario_name: str,
        language: str,
        deps_context: str,
        system_code: str,
        assertion_library: str = "",
    ) -> str:
        """Executa tools de planejamento de forma determinística e embute no prompt."""
        sections = []
        steps: List[str] = []
        try:
            steps_json = self.invoke_registered_tool(
                extract_scenario_steps_tool,
                {"feature_content": feature_content, "scenario_name": scenario_name},
            )
            sections.append(f"steps_tool={steps_json}")
            parsed = json.loads(steps_json)
            steps = parsed.get("steps", []) if isinstance(parsed, dict) else []
        except Exception:
            pass
        try:
            deps_json = self.invoke_registered_tool(
                dependency_resolution_tool,
                {"language": language, "deps_context": deps_context},
            )
            sections.append(f"deps_tool={deps_json}")
        except Exception:
            pass
        try:
            focal_json = self.invoke_registered_tool(
                focal_context_tool,
                {
                    "feature_content": feature_content,
                    "scenario_name": scenario_name,
                    "system_code_summary": system_code,
                    "max_snippets": 5,
                },
            )
            sections.append(f"focal_context_tool={focal_json}")
        except Exception:
            pass
        if steps:
            try:
                assertion_json = self.invoke_registered_tool(
                    assertion_plan_tool,
                    {
                        "steps": steps,
                        "language": language,
                        "assertion_library": assertion_library,
                    },
                )
                sections.append(f"assertion_plan_tool={assertion_json}")
            except Exception:
                pass
        if not sections:
            return ""
        return "## Tool Insights (determinísticos)\n" + "\n".join(sections)

    @staticmethod
    def _compact_prompt_block(text: Optional[str], max_chars: int) -> str:
        if not text:
            return ""
        compact = str(text).strip()
        compact = compact.replace("\r\n", "\n")
        while "\n\n\n" in compact:
            compact = compact.replace("\n\n\n", "\n\n")
        if len(compact) <= max_chars:
            return compact
        suffix = f"\n... [truncated {len(compact) - max_chars} chars]"
        head = compact[: max(0, max_chars - len(suffix))]
        return head + suffix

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
        step_defs_files   = self._get_step_definition_entries(snapshot)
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
        system_code   = read_system_code_files(system_code_files, info.file_extension, max_chars_per_file=1200)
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

    @staticmethod
    def _get_step_definition_entries(snapshot: dict) -> List[dict]:
        step_defs_files = snapshot.get("step_definitions_files", [])
        if step_defs_files:
            return step_defs_files

        snapshot_step_def = snapshot.get("snapshot_step_definition_file")
        if isinstance(snapshot_step_def, dict):
            return [snapshot_step_def]

        legacy_step_def = snapshot.get("step_definitions_file")
        if isinstance(legacy_step_def, dict):
            return [legacy_step_def]

        return []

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
        compact_lang_context = self._compact_prompt_block(lang_context, 600)
        compact_deps_context = self._compact_prompt_block(deps_context, 1200)
        compact_system_code = self._compact_prompt_block(system_code, 1800)
        compact_feature = self._compact_prompt_block(feature_content, 3500)
        tool_insights = self._compact_prompt_block(
            self._build_tool_insights(
                feature_content,
                scenario_name,
                info.language,
                deps_context,
                system_code,
                project_knowledge.assertion_library if project_knowledge else "",
            ),
            900,
        )

        knowledge_section = ""
        if project_knowledge:
            compact_knowledge = project_knowledge.to_context_string(max_chars=900)
            knowledge_section = f"\n\n{compact_knowledge}\n"

        prompt_sections = {
            "lang_context": len(compact_lang_context),
            "deps_context": len(compact_deps_context),
            "project_knowledge": len(knowledge_section),
            "tool_insights": len(tool_insights),
            "feature_content": len(compact_feature),
            "system_code": len(compact_system_code),
            "steps": len(steps_list),
        }

        prompt = f"""\
Project context:

{compact_lang_context}
{compact_deps_context}
{knowledge_section}
{tool_insights}

## Feature File (complete)
```gherkin
{compact_feature}
```

## Target Scenario
{scenario_name}

## Steps to Implement
{steps_list}

## Available System Files (complete)
{compact_system_code if compact_system_code != "_Nenhum arquivo de sistema_" else "None"}

Return only valid JSON:
{{
  "strategy": "Implementation approach using the available project context",
  "warnings": ["project-specific pitfall 1", "project-specific pitfall 2"]
}}
"""
        try:
            log.debug(
                "  🧮 Planning prompt sections: "
                + ", ".join(f"{name}={size}" for name, size in prompt_sections.items())
            )
            log.debug(f"  📤 Sending prompt to LLM ({len(prompt)} chars)")
            
            raw = self._invoke_planning_llm(prompt)
            
            # Log response for debugging
            log.debug(f"  📨 AIMessage.content (primeiros 300 chars): {raw[:300]}")

            # Retry único se vier resposta de handshake/pedido de contexto
            if self._is_context_request_response(raw):
                log.warning("  ⚠️  LLM retornou handshake/pedido de contexto, retryando com reforço...")
                retry_prompt = (
                    "CRITICAL: You already have all context in this same message. "
                    "Do NOT ask for another message. Return final JSON now.\n\n"
                    + prompt
                )
                raw = self._invoke_planning_llm(retry_prompt)
                log.debug(f"  📨 Retry response (primeiros 300 chars): {raw[:300]}")
                if self._is_context_request_response(raw):
                    raise ValueError("LLM asked for context instead of analyzing")
            
            # Limpa markdown e extrai JSON
            import re as _re
            raw_clean = _re.sub(r"```(?:json)?\n?([\s\S]+?)```", r"\1", raw).strip()
            
            # Tenta encontrar objeto JSON
            m = _re.search(r'\{[\s\S]*\}', raw_clean)
            if not m:
                # Fallback: se LLM pediu snapshot ou não retornou JSON
                if "provide" in raw.lower() and "snapshot" in raw.lower():
                    log.warning("  ⚠️  LLM pediu snapshot (ignorando prompt) - usando fallback")
                else:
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
            
            # NOVO: Rejeita se LLM pedir contexto ao invés de analisar
            if self._is_context_request_response(strategy):
                log.warning(f"  ⚠️  LLM pediu contexto ao invés de analisar: {strategy[:80]}")
                raise ValueError("LLM asked for context instead of analyzing")
            
            # Garante que warnings é lista de strings
            if isinstance(warnings, list):
                # Filtra warnings que pedem contexto
                warnings = [str(w).strip() for w in warnings if w and "not received" not in str(w).lower()]
            else:
                log.warning(f"  ⚠️  Warnings não é lista: {type(warnings)}")
                warnings = []
            
            log.info(f"  ✓ Strategy definida: {strategy[:60]}...")
            if warnings:
                log.info(f"  ⚠️  {len(warnings)} warning(s) identificado(s)")
                for i, warning in enumerate(warnings[:5], 1):  # Mostrar até 5 warnings
                    log.info(f"     {i}. {warning}")
                if len(warnings) > 5:
                    log.info(f"     ... e mais {len(warnings) - 5} warning(s)")
            
            return strategy, warnings
            
        except Exception as e:
            log.warning(f"  ⚠️  PlanningAgent LLM falhou: {e}")
            if 'raw' in locals():
                log.debug(f"  Raw response: {raw[:300]}")
                # Se LLM pediu snapshot ao invés de analisar
                if "provide" in raw.lower() and ("snapshot" in raw.lower() or "context" in raw.lower()):
                    log.warning("  💡 Dica: LLM ignorou o prompt e pediu mais contexto")

        # Fallback determinístico (sempre retorna algo útil)
        log.info("  🔄 Usando estratégia fallback (determinística)")
        
        # Cria warnings baseados em heurísticas
        fallback_warnings = []
        
        # Warning baseado em linguagem
        if info.language == "nodejs":
            if "typescript" in info.variant.lower():
                fallback_warnings.append("Importe tipos do @types/cucumber e @types/node")
            fallback_warnings.append("Use async/await para operações assíncronas")
            if "express" in deps_context.lower():
                fallback_warnings.append("Importe a instância do app Express corretamente")
        elif info.language == "ruby":
            fallback_warnings.append("Use require_relative para importar helpers locais")
            if "capybara" in deps_context.lower():
                fallback_warnings.append("Configure driver do Capybara antes dos testes")
        elif info.language == "java":
            fallback_warnings.append("Adicione imports necessários (cucumber.java.en.*)")
            if "spring" in deps_context.lower():
                fallback_warnings.append("Use injeção de dependências do Spring")
        
        strategy = (
            f"Implemente todos os {len(steps)} steps usando as bibliotecas disponíveis. "
            f"Siga os padrões do projeto e evite código placeholder."
        )
        
        return strategy, fallback_warnings

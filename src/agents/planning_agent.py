"""
PlanningAgent — Analisa o snapshot e cria um plano de execução estruturado.

Responsabilidades:
- Ler e entender o contexto completo do projeto (feature, dependências, sistema)
- Detectar dinamicamente linguagem/versão/framework SEM hardcoding
- Identificar os steps a implementar e possíveis armadilhas
- Produzir um ExecutionPlan que guia UnifiedStepsAgent e CorrectionAgent

O PlanningAgent NÃO gera código — apenas planeja.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agents import agent_telemetry as telem
from src.agents.project_tools import get_planning_tools
from src.core.codebase_context import CodebaseContextBuilder
from src.core.project_analyzer import ProjectKnowledge, analyze_project
from src.core.project_info import ProjectInfo, extract_scenario_steps, read_system_code_files
from src.core.step_coverage import extract_step_patterns
from src.utils.logger import log


# ═══════════════════════════════════════════════════════════════════
# ExecutionPlan — saída estruturada do PlanningAgent
# ═══════════════════════════════════════════════════════════════════

@dataclass
class ExecutionPlan:
    """
    Plano de execução produzido pelo PlanningAgent.
    Passado integralmente para UnifiedStepsAgent e CorrectionAgent.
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
    rag_enabled:         bool = False
    memory_context:      str = ""
    codebase_context:    str = ""
    steps_present_in_target_file: List[str] = field(default_factory=list)
    # Implementação de referência: conteúdo completo de step definitions existentes
    # no mesmo projeto. Usado como guia de estilo (imports, helpers, convenções).
    reference_step_definitions: str = ""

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
        if self.memory_context:
            parts.append("")
            parts.append(self.memory_context)
        if self.codebase_context:
            parts.append("")
            parts.append(self.codebase_context)
        
        if self.steps_present_in_target_file:
            parts.append("")
            parts.append("## ⛔ Padrões JÁ implementados no arquivo alvo (NÃO redefinir):")
            parts.extend(f"  - {p}" for p in self.steps_present_in_target_file)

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

The user message contains the project context. Analyze it and return only valid JSON with:
- "strategy": concise implementation approach (1-2 sentences)
- "warnings": project-specific pitfalls (array of strings)

If the feature has a Background or scenarios share state, the strategy must address
setup/teardown via Before/After hooks and idempotent Background steps.

Use the available tools to inspect project structure, dependencies, focal code, and
existing hooks/World/support patterns when you need more context.
Return only JSON. No markdown or extra prose."""


class PlanningAgent:
    """
    Agente de planejamento: analisa snapshot e produz ExecutionPlan.

    A maior parte do trabalho é determinístico (leitura de arquivos,
    detecção de dependências). O LLM é usado apenas para:
    - Identificar estratégia de implementação
    - Detectar possíveis armadilhas específicas do projeto
    """

    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None):
        """Inicializa o agente de planejamento auto-contido (create_agent ReAct + memória)."""
        self.llm = llm
        self.capabilities = getattr(llm, "_brin_capabilities", None)
        self.timeout_seconds = timeout_seconds
        self.tool_timeout_seconds = 15
        self.codebase_context_builder = CodebaseContextBuilder()

        # create_agent é construído lazy (system prompt é estável aqui, mas mantemos o padrão).
        self.checkpointer = InMemorySaver()
        self.thread_id = f"planning-{uuid4().hex[:8]}"
        self._agent = None
        self._agent_system_prompt: Optional[str] = None

        # Telemetria acumulada (extraída do result de cada invoke).
        self._prompt_artifacts: List[Dict[str, Any]] = []
        self._tool_events: List[Any] = []
        self._context_reset_events: List[Dict[str, Any]] = []
        self._usage_ai_offsets: Dict[str, int] = {}
        self._tool_message_offsets: Dict[str, int] = {}

        if self.capabilities is not None:
            cap = self.capabilities
            log.info(
                f"  🧩 Capabilities: tools={cap.supports_tools} "
                f"json_mode={cap.supports_json_mode} prefill={cap.supports_prefill_assistant}"
            )

    def _ensure_agent(self, system_prompt: str) -> None:
        """(Re)constrói o create_agent quando o system prompt muda."""
        if self._agent is not None and system_prompt == self._agent_system_prompt:
            return
        self._agent_system_prompt = system_prompt
        self._agent = create_agent(
            model=self.llm,
            tools=get_planning_tools(),     # ← o LLM chama estas tools sozinho (ReAct)
            system_prompt=system_prompt,
            checkpointer=self.checkpointer,
            name="PlanningAgent",
        )

    def _invoke_agent(self, user_prompt: str) -> Any:
        """Invoca o grafo create_agent (ReAct); recupera se estourar o recursion_limit."""
        return telem.invoke_react_with_recovery(
            self._agent, self.llm, user_prompt,
            thread_id=self.thread_id,
            recursion_limit=32,
            system_prompt=getattr(self, "_agent_system_prompt", None),
            agent_label="PlanningAgent",
            timeout_seconds=getattr(self, "timeout_seconds", None),
        )

    # ------------------------------------------------------------------
    # Contrato consumido pelo pipeline (telemetria via agent_telemetry)
    # ------------------------------------------------------------------
    def consume_prompt_artifacts(self) -> List[Dict[str, Any]]:
        artifacts = list(self._prompt_artifacts)
        self._prompt_artifacts = []
        return artifacts

    def clear_prompt_artifacts(self) -> None:
        self._prompt_artifacts = []

    def get_tool_runtime_summary(self) -> Dict[str, Any]:
        return telem.summarize_tool_events(self._tool_events)

    def consume_tool_runtime_summary(self) -> Dict[str, Any]:
        summary = telem.summarize_tool_events(self._tool_events)
        self._tool_events = []
        return summary

    def clear_tool_runtime_events(self) -> None:
        self._tool_events = []

    def consume_context_reset_summary(self) -> Dict[str, Any]:
        events = list(self._context_reset_events)
        self._context_reset_events = []
        return {"reset_count": len(events), "events": events}

    def set_thread_id(self, thread_id: str) -> None:
        self.thread_id = thread_id
        log.debug(f"  🔑 PlanningAgent: thread_id atualizado → {thread_id}")

    def _usage_from_result(self, result: Any) -> Dict[str, Any]:
        return telem.usage_delta_from_result(
            result,
            llm=self.llm,
            thread_id=self.thread_id,
            ai_offsets=self._usage_ai_offsets,
        )

    def _tool_events_from_result(self, result: Any) -> List[Any]:
        return telem.extract_tool_events_delta(
            result,
            thread_id=self.thread_id,
            tool_offsets=self._tool_message_offsets,
            agent_label="PlanningAgent",
        )

    def clear_memory(
        self,
        *,
        reason: str = "manual",
        emit_log: bool = True,
        reset_thread_id: bool = False,
    ) -> None:
        previous = self.thread_id
        if reset_thread_id:
            self.thread_id = f"planning-{uuid4().hex[:8]}"
        self._context_reset_events.append({
            "timestamp": datetime.now().isoformat(),
            "agent_name": "PlanningAgent",
            "reason": reason,
            "previous_thread_id": previous,
            "current_thread_id": self.thread_id,
        })
        if emit_log:
            log.debug(f"  🗑️  Contexto resetado para PlanningAgent (reason={reason})")

    # Registro manual de prompts (estratégia/retry).
    def record_prompt_artifact(
        self,
        *,
        kind: str,
        system_prompt: str,
        user_prompt: str,
        prefill: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        artifact = telem.new_prompt_artifact(
            kind=kind,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            prefill=prefill or "",
            metadata=metadata,
        )
        self._prompt_artifacts.append(artifact)
        return artifact["artifact_id"]

    def record_prompt_response(self, artifact_id: Optional[str], response_text: Any, **kwargs: Any) -> None:
        usage = kwargs.get("usage") or getattr(self, "_pending_usage", None)
        telem.attach_response_text(self._prompt_artifacts, artifact_id, response_text, usage=usage)
        self._pending_usage = None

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
        """Invoca o agente de planejamento (create_agent ReAct, contrato {"messages"})."""
        self._ensure_agent(_SYSTEM_PROMPT)
        result = self._invoke_agent(prompt)
        self._pending_usage = self._usage_from_result(result)
        self._tool_events.extend(self._tool_events_from_result(result))
        return telem.last_ai_text(result)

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
        
        # 2. Arquivo alvo — o snapshot DESIGNA o arquivo ground-truth a gerar (autoritativo);
        #    a heurística só entra para snapshots antigos que não trazem esse caminho.
        designated_target = self._designated_target_entry(snapshot)
        target_file = self._resolve_target_file(
            designated_target, step_defs_files, snapshot_path, info, scenario_name
        )

        # 2.5. Análise do projeto (helpers, utilities, patterns) sem vazar o target real
        try:
            project_knowledge = analyze_project(
                snapshot_path,
                repository,
                language,
                target_file=target_file,
            )
            log.info(
                f"  📚 ProjectKnowledge: {len(project_knowledge.available_utilities)} utilities, "
                f"HTTP={project_knowledge.http_client}, "
                f"Assertions={project_knowledge.assertion_library}"
            )
        except Exception as e:
            log.warning(f"  ⚠️  ProjectAnalyzer falhou: {e}")
            project_knowledge = None

        # 3. Steps a implementar
        steps = extract_scenario_steps(feature_content, scenario_name)
        log.info(f"  📋 {len(steps)} step(s) identificado(s)")

        # 4. Contexto formatado (determinístico)
        lang_context  = info.format_lang_context()
        deps_context  = info.format_deps_for_prompt()
        system_code   = self._build_system_code_summary(
            system_code_files=system_code_files,
            info=info,
            snapshot_path=snapshot_path,
            project_knowledge=project_knowledge,
            target_file=target_file,
            max_chars_per_file=4000,
        )
        build_summary = self._format_build_summary(info)
        codebase_context = self.codebase_context_builder.build_context(
            repo_path=Path(snapshot_path),
            language=language,
            target_file=Path(target_file),
            scenario_name=scenario_name,
            feature_content=feature_content,
            max_files=3,
        )

        # 4.5. NÃO montar "referência de estilo" a partir de `step_definitions_files`:
        # esse campo é o CONTEÚDO ORIGINAL do repo (o gabarito), APAGADO do disco e
        # mantido APENAS para avaliação de reprodução. Injetá-lo no prompt vazaria a
        # resposta. Convenções de estilo devem vir só de arquivos que continuam em disco
        # (env.rb/hooks/World via codebase_context), nunca do gabarito.
        reference_step_definitions: str = ""

        # 4.6. Padrões já presentes no arquivo alvo (evita redefinições)
        steps_present_in_target_file = self._existing_target_step_patterns(
            snapshot_path=snapshot_path,
            target_file=target_file,
            language=language,
            designated_target=designated_target,
        )

        # 5. LLM: estratégia e avisos
        strategy, warnings = self._ask_llm_for_strategy(
            info=info,
            feature_content=feature_content,
            scenario_name=scenario_name,
            snapshot_path=snapshot_path,
            target_file=target_file,
            steps=steps,
            lang_context=lang_context,
            deps_context=deps_context,
            system_code=system_code,
            project_knowledge=project_knowledge,  # NOVO: passa conhecimento do projeto
            codebase_context=codebase_context,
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
            codebase_context=codebase_context,
            steps_present_in_target_file=steps_present_in_target_file,
            reference_step_definitions=reference_step_definitions,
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

    @staticmethod
    def _designated_target_entry(snapshot: dict) -> Optional[dict]:
        """Arquivo de step definitions que ESTE snapshot manda gerar (o ground truth).

        É o alvo AUTORITATIVO — o caminho já vem pronto no snapshot. NÃO pode ser
        escolhido por heurística: gerar em outro arquivo (ex.: `item.rb`) produz o
        arquivo errado, faz o gate ocultar o arquivo errado (vazando o ground truth
        real) e compara contra o alvo errado. Vale para TODAS as linguagens.
        """
        for key in (
            "snapshot_step_definition_file",
            "step_definition_file",
            "step_definitions_file",
        ):
            entry = snapshot.get(key)
            if isinstance(entry, dict):
                return entry
        return None

    def _resolve_target_file(
        self,
        designated_target: Optional[dict],
        step_defs_files: List[dict],
        snapshot_path: str,
        info: ProjectInfo,
        scenario_name: str,
    ) -> str:
        snapshot_root = Path(snapshot_path)

        # ALVO AUTORITATIVO: o snapshot designa exatamente o arquivo a gerar (ground
        # truth). Usa-o direto — nada de heurística quando ele existe.
        if isinstance(designated_target, dict):
            resolved = self._resolve_step_entry_path(designated_target, snapshot_root, info.file_extension)
            if resolved is not None:
                log.info(f"  🎯 Alvo designado pelo snapshot: {resolved}")
                return str(resolved)

        # Fallback heurístico: apenas para snapshots que NÃO designam o arquivo alvo.
        log.warning("  ⚠️  Snapshot sem arquivo alvo designado — usando heurística de seleção")
        scenario_terms = self._scenario_terms(scenario_name)

        candidates: List[Path] = []
        for entry in step_defs_files:
            resolved = self._resolve_step_entry_path(entry, snapshot_root, info.file_extension)
            if resolved is not None:
                candidates.append(resolved)

        if not candidates:
            return str(snapshot_root / f"steps{info.file_extension}")

        scored = [
            (self._score_target_candidate(candidate, scenario_terms, info.file_extension), candidate)
            for candidate in candidates
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_candidate = scored[0]

        if info.language != "java" and self._looks_like_shared_step_file(best_candidate) and best_score < 40:
            return str(self._synthesize_target_file(snapshot_root, candidates, info.file_extension, scenario_name))

        return str(best_candidate)

    @staticmethod
    def _resolve_step_entry_path(entry: dict, snapshot_root: Path, file_extension: str) -> Optional[Path]:
        if not isinstance(entry, dict):
            return None
        abs_path = entry.get("abs_path")
        if abs_path:
            return Path(abs_path)
        rel_path = entry.get("path")
        if rel_path:
            return snapshot_root / rel_path
        return snapshot_root / f"steps{file_extension}"

    @staticmethod
    def _existing_target_step_patterns(
        *,
        snapshot_path: str,
        target_file: str,
        language: str,
        designated_target: Optional[dict],
    ) -> List[str]:
        """Extrai steps existentes só em snapshots legados sem alvo designado.

        Em snapshots modernos, o target é o arquivo que esta trajetória deve gerar.
        Ele pode conter o gabarito original ou uma tentativa anterior no mesmo disco
        (por exemplo, na rodada rag_off antes da rag_on). Ler esse arquivo e marcar
        seus steps como "não redefinir" contamina o prompt e paralisa a geração.
        """
        if isinstance(designated_target, dict):
            log.debug(
                "  ℹ️  Arquivo alvo designado não será lido como fonte de "
                "steps já implementados"
            )
            return []

        try:
            target_abs = Path(snapshot_path) / target_file
            if not target_abs.exists():
                return []
            existing_code = target_abs.read_text(encoding="utf-8", errors="replace")
            steps_present = extract_step_patterns(existing_code, language)
            if steps_present:
                log.info(
                    f"  📌 {len(steps_present)} step(s) já no arquivo alvo "
                    f"(serão protegidos contra redefinição)"
                )
            return steps_present
        except Exception as e:
            log.debug(f"  ℹ️  Não foi possível ler arquivo alvo existente: {e}")
            return []

    # NOTE: `_build_reference_step_definitions` foi REMOVIDO de propósito. Ele lia o
    # conteúdo de `step_definitions_files` (o gabarito original, apagado do disco, que
    # existe só para avaliação de reprodução) e o injetava no prompt de geração — um
    # vazamento do ground truth. Não reintroduzir.

    @staticmethod
    def _scenario_terms(scenario_name: str) -> List[str]:
        raw_terms = re.findall(r"[A-Za-z0-9]+", scenario_name or "")
        stopwords = {
            "a",
            "an",
            "and",
            "are",
            "be",
            "by",
            "for",
            "from",
            "i",
            "in",
            "into",
            "is",
            "it",
            "of",
            "on",
            "or",
            "the",
            "to",
            "with",
        }
        terms: List[str] = []
        for term in raw_terms:
            lowered = term.lower()
            if len(lowered) < 3 or lowered in stopwords:
                continue
            if lowered not in terms:
                terms.append(lowered)
        return terms[:8]

    @staticmethod
    def _score_target_candidate(candidate: Path, scenario_terms: List[str], file_extension: str) -> int:
        score = 0
        name = candidate.stem.lower()
        path_text = str(candidate).lower()

        if candidate.suffix.lower() == file_extension.lower():
            score += 20
        if candidate.parent.name in {"step_definitions", "steps"}:
            score += 20
        if name.endswith("_steps") or name.endswith(".steps"):
            score += 10
        if any(part in {"support", "helpers", "shared"} for part in candidate.parts):
            score -= 20

        shared_names = {
            "common",
            "env",
            "hooks",
            "hook",
            "world",
            "support",
            "shared",
            "generic",
            "base",
            "steps",
        }
        if name in shared_names or any(name.startswith(f"{shared}_") for shared in shared_names):
            score -= 40

        for term in scenario_terms:
            if term in name:
                score += 12
            elif term in path_text:
                score += 6

        return score

    @staticmethod
    def _looks_like_shared_step_file(candidate: Path) -> bool:
        shared_names = {
            "common",
            "env",
            "hooks",
            "hook",
            "world",
            "support",
            "shared",
            "generic",
            "base",
        }
        stem = candidate.stem.lower()
        return (
            stem in shared_names
            or any(stem.startswith(f"{shared}_") for shared in shared_names)
            or "support" in {part.lower() for part in candidate.parts}
        )

    def _synthesize_target_file(
        self,
        snapshot_root: Path,
        candidates: List[Path],
        file_extension: str,
        scenario_name: str,
    ) -> Path:
        step_dir = self._resolve_step_definition_dir(snapshot_root, candidates)
        slug = self._slugify_identifier(scenario_name or "generated")
        if not slug.endswith("_steps"):
            slug = f"{slug}_steps"
        return step_dir / f"{slug}{file_extension}"

    @staticmethod
    def _resolve_step_definition_dir(snapshot_root: Path, candidates: List[Path]) -> Path:
        for candidate in candidates:
            if candidate.parent.name in {"step_definitions", "steps"}:
                return candidate.parent
        for pattern in ("**/features/**/step_definitions", "**/features/**/steps"):
            match = next(snapshot_root.glob(pattern), None)
            if match is not None:
                return match
        return snapshot_root / "features" / "step_definitions"

    @staticmethod
    def _slugify_identifier(text: str) -> str:
        slug = re.sub(r"[^A-Za-z0-9]+", "_", text or "").strip("_").lower()
        return slug or "generated"

    def _build_system_code_summary(
        self,
        *,
        system_code_files: List[dict],
        info: ProjectInfo,
        snapshot_path: str,
        project_knowledge: Optional[ProjectKnowledge],
        target_file: str,
        max_chars_per_file: int,
    ) -> str:
        explicit_summary = read_system_code_files(
            system_code_files,
            info.file_extension,
            max_chars_per_file=max_chars_per_file,
        )
        fallback_entries = self._collect_fallback_system_code_entries(
            snapshot_path=snapshot_path,
            project_knowledge=project_knowledge,
            target_file=target_file,
            max_files=3,
        )
        fallback_summary = read_system_code_files(
            fallback_entries,
            info.file_extension,
            max_chars_per_file=max_chars_per_file,
        )

        if explicit_summary == "_Nenhum arquivo de sistema_":
            return fallback_summary
        if fallback_summary == "_Nenhum arquivo de sistema_":
            return explicit_summary
        return f"{explicit_summary}\n\n{fallback_summary}"

    def _collect_fallback_system_code_entries(
        self,
        *,
        snapshot_path: str,
        project_knowledge: Optional[ProjectKnowledge],
        target_file: str,
        max_files: int,
    ) -> List[dict]:
        if not project_knowledge:
            return []

        snapshot_root = Path(snapshot_path)
        target_path = Path(target_file).resolve()
        candidates: List[Path] = []
        seen = set()

        for support_file in project_knowledge.support_files:
            parsed = self._extract_repo_path_reference(support_file)
            if not parsed:
                continue
            candidate = snapshot_root / parsed
            resolved = candidate.resolve()
            if resolved == target_path or not candidate.exists() or resolved in seen:
                continue
            seen.add(resolved)
            candidates.append(candidate)
            if len(candidates) >= max_files:
                break

        if len(candidates) < max_files:
            for signature in project_knowledge.available_utilities.values():
                parsed = self._extract_bracket_path(signature)
                if not parsed:
                    continue
                candidate = snapshot_root / parsed
                resolved = candidate.resolve()
                if resolved == target_path or not candidate.exists() or resolved in seen:
                    continue
                seen.add(resolved)
                candidates.append(candidate)
                if len(candidates) >= max_files:
                    break

        entries: List[dict] = []
        for candidate in candidates[:max_files]:
            try:
                entries.append(
                    {
                        "name": candidate.name,
                        "path": str(candidate.relative_to(snapshot_root)),
                        "content": candidate.read_text(encoding="utf-8", errors="replace"),
                    }
                )
            except Exception:
                continue
        return entries

    @staticmethod
    def _extract_repo_path_reference(raw_value: str) -> Optional[str]:
        match = re.match(r"^\s*(.+?)(?:\s+\([^)]*\))?\s*$", raw_value or "")
        if not match:
            return None
        value = match.group(1).strip()
        return value or None

    @staticmethod
    def _extract_bracket_path(raw_value: str) -> Optional[str]:
        match = re.search(r"\[([^\]]+)\]", raw_value or "")
        if not match:
            return None
        value = match.group(1).strip()
        return value or None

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
        snapshot_path: str,
        target_file: str,
        steps: List[str],
        lang_context: str,
        deps_context: str,
        system_code: str,
        project_knowledge: Optional[ProjectKnowledge] = None,
        codebase_context: str = "",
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
        compact_codebase = self._compact_prompt_block(codebase_context, 1800)
        knowledge_section = ""
        if project_knowledge:
            compact_knowledge = project_knowledge.to_context_string(max_chars=900)
            knowledge_section = f"\n\n{compact_knowledge}\n"

        prompt_sections = {
            "lang_context": len(compact_lang_context),
            "deps_context": len(compact_deps_context),
            "project_knowledge": len(knowledge_section),
            "feature_content": len(compact_feature),
            "system_code": len(compact_system_code),
            "codebase_context": len(compact_codebase),
            "steps": len(steps_list),
        }

        prompt = f"""\
Project context:

Agent/tool policy:
- Use the available tools to inspect project structure, dependencies, focal code,
  and assertion patterns BEFORE deciding the strategy.
- Call each tool with COMPLETE arguments (scenario, steps, repo_path, target_file);
  never call tools with empty or null arguments.
- Do not ask for more context — everything is in this message or fetchable via tools.

{compact_lang_context}
{compact_deps_context}
{knowledge_section}
{compact_codebase}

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
            log.debug(f"  ▶ PlanningAgent (ReAct): invocando agente ({len(prompt)} chars)")

            artifact_id = self.record_prompt_artifact(
                kind="planning_strategy",
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=prompt,
                metadata={
                    "scenario_name": scenario_name,
                    "language": info.language,
                    "step_count": len(steps),
                    "prompt_sections": prompt_sections,
                },
            )
            raw = self._invoke_planning_llm(prompt)
            self.record_prompt_response(artifact_id, raw)
            
            # Log response for debugging
            log.debug(f"  ◀ PlanningAgent resposta final (primeiros 300 chars): {raw[:300]}")

            # Retry único se vier resposta de handshake/pedido de contexto
            if self._is_context_request_response(raw):
                log.warning("  ⚠️  LLM retornou handshake/pedido de contexto, retryando com reforço...")
                retry_prompt = (
                    "CRITICAL: You already have all context in this same message. "
                    "Do NOT ask for another message. Return final JSON now.\n\n"
                    + prompt
                )
                retry_artifact_id = self.record_prompt_artifact(
                    kind="planning_strategy_retry",
                    system_prompt=_SYSTEM_PROMPT,
                    user_prompt=retry_prompt,
                    metadata={
                        "scenario_name": scenario_name,
                        "language": info.language,
                        "step_count": len(steps),
                        "retry_reason": "context_request_response",
                    },
                )
                raw = self._invoke_planning_llm(retry_prompt)
                self.record_prompt_response(retry_artifact_id, raw)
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
            if getattr(info, "is_typescript", False):
                fallback_warnings.append("Import the available @types packages when TypeScript types are required.")
            fallback_warnings.append("Use async/await for asynchronous work.")
            if "express" in deps_context.lower():
                fallback_warnings.append("Import the Express app/test server from the existing project helper.")
        elif info.language == "ruby":
            fallback_warnings.append("Use require_relative when importing local helpers.")
            if "capybara" in deps_context.lower():
                fallback_warnings.append("Configure the Capybara driver before exercising browser steps.")
        elif info.language == "java":
            fallback_warnings.append("Add the required io.cucumber.java.en imports.")
            if "spring" in deps_context.lower():
                fallback_warnings.append("Reuse the existing Spring dependency injection style.")
        
        strategy = (
            f"Implemente todos os {len(steps)} steps solicitados usando apenas as bibliotecas disponíveis. "
            "Siga os padrões existentes do projeto e evite código placeholder."
        )
        
        return strategy, fallback_warnings

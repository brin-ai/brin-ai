"""
Pipeline — Orquestrador dos três agentes.

Fluxo por snapshot:
  1. PlanningAgent   → analisa snapshot, produz ExecutionPlan
  2. StepsAgent      → gera código a partir do plano
  3. [Docker]        → executa e valida
  4. CorrectionAgent → corrige com base no erro + histórico acumulado
  5. [Docker]        → re-executa
  6. Repete 4-5 até max_attempts ou sucesso

ErrorHistory acumula os erros de TODAS as tentativas e é passado ao
CorrectionAgent a cada rodada, garantindo aprendizado incremental.

Métricas de efetividade (compilation, execution, reproduction) são coletadas
em tempo real durante a execução.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import hashlib
from pathlib import Path
import re
from typing import Any, Literal, Optional, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.agents.correction_agent import CorrectionAgent
from src.agents.planning_agent import ExecutionPlan, PlanningAgent
from src.agents.steps_agent import StepsAgent
from src.core.project_analyzer import ProjectKnowledge
from src.core.docker_runner import run_docker
from src.core.error_analysis import AttemptRecord, ErrorAnalysis, ErrorHistory
from src.core.patch_reranker import PatchCandidate, rank_patch_candidates, summarize_patch_attempts
from src.core.pre_execution_gate import run_pre_execution_gate
from src.core.language_router import LanguageRouter
from src.core.llm_costs import (
    format_cost_usd,
    summarize_pipeline_cost,
    summarize_prompt_artifact_costs,
)
from src.core.permissions import fix_permissions_on_host
from src.core.project_info import ProjectInfo
from src.core.trajectory_saver import TrajectorySaver  # NOVO
from src.core.effectiveness import (
    collect_execution_metrics,
    collect_reproduction_metrics,
    init_effectiveness,
)
from src.rag.domain_inference import infer_domain_from_feature  # NOVO: Phase 2
from src.utils.code_extractor import contains_generation_artifacts, sanitize_code_artifacts
from src.utils.cucumber_parser import parse_cucumber_output, tests_passed
from src.utils.logger import log


class PipelineState(TypedDict, total=False):
    """Estado compartilhado entre os nós do workflow LangGraph do pipeline."""

    thread_id: str
    snapshot: dict[str, Any]
    repo: str
    lang: str
    snapshot_path: str
    result: dict[str, Any]
    plan_payload: dict[str, Any]
    feature_domain: str
    local_history_payload: list[dict[str, Any]]
    repo_history_payload: list[dict[str, Any]]
    current_code: Optional[str]
    error_log: Optional[str]
    last_error_category: Optional[str]
    consecutive_same_error: int
    final_effectiveness: Optional[dict[str, Any]]
    original_code: Optional[str]
    attempt: int
    status: str


def _extract_system_code_exports(content: str, language: str) -> list[str]:
    """Extracts top-level public/exported identifier names from a system code file."""
    if not content:
        return []
    names: list[str] = []
    if language in ("typescript", "javascript", "nodejs"):
        for m in re.finditer(
            r"\bexport\s+(?:default\s+)?(?:abstract\s+)?(?:class|function|const|let|interface|type|enum)\s+(\w+)",
            content,
        ):
            names.append(m.group(1))
    elif language == "ruby":
        for m in re.finditer(r"\b(?:class|module)\s+([A-Z]\w*)", content):
            names.append(m.group(1))
    elif language == "java":
        for m in re.finditer(
            r"\bpublic\s+(?:abstract\s+)?(?:class|interface|enum)\s+(\w+)", content
        ):
            names.append(m.group(1))
    return names


def _compute_system_code_coverage(
    final_code: str,
    system_code_files: list,
    language: str,
) -> dict:
    """
    Checks how many system code files are referenced in the generated step definitions.

    A file is considered "used" if its module stem (e.g. UserClient from UserClient.ts)
    or any top-level exported/public name from its content appears in the generated code.

    Returns:
        system_codes_total  — number of system code files for this snapshot (0 if none)
        system_codes_used   — how many are referenced in final_code
        uses_all_system_codes — True/False when files exist, None when snapshot has no files
    """
    total = len(system_code_files or [])
    if total == 0:
        return {"system_codes_total": 0, "system_codes_used": 0, "uses_all_system_codes": None}

    if not (final_code or "").strip():
        return {"system_codes_total": total, "system_codes_used": 0, "uses_all_system_codes": False}

    lang_norm = (language or "").lower()

    used_count = 0
    for sc in system_code_files:
        path_val = sc.get("path") or sc.get("name") or ""
        name_val = sc.get("name") or (Path(path_val).name if path_val else "")
        stem = Path(name_val).stem if name_val else (Path(path_val).stem if path_val else "")
        content = sc.get("content") or ""

        if stem and re.search(rf"\b{re.escape(stem)}\b", final_code):
            used_count += 1
            continue

        exported = _extract_system_code_exports(content, lang_norm)
        if any(re.search(rf"\b{re.escape(n)}\b", final_code) for n in exported if n):
            used_count += 1

    return {
        "system_codes_total": total,
        "system_codes_used": used_count,
        "uses_all_system_codes": used_count == total,
    }


class Pipeline:
    """
    Orquestra os três agentes para um snapshot.

    O estado de curto prazo vive no PipelineState do LangGraph e é persistido
    pelo checkpointer por thread. A memória de longo prazo fica no store do
    LangGraph, namespaceada por repositório para reaproveitar lições entre
    snapshots sem espalhar estado manual fora do grafo.
    """

    def __init__(
        self,
        planning_agent:    PlanningAgent,
        steps_agent:       StepsAgent,
        correction_agent:  CorrectionAgent,
        llm:               Any,  # NOVO: LLM para criar agentes especializados
        max_attempts:      int = 4,
        docker_timeout:    int = 600,
        llm_timeout:       int = 300,
        dry_run:           bool = False,
        use_diffs:         bool = True,
        use_specialized_agents: bool = True,  # NOVO: usar agentes especializados
        use_rag:           bool = False,  # NOVO: usar RAG
        correction_mode: Literal["baseline_json_diff", "search_replace_first"] = "baseline_json_diff",
    ):
        self.planning_agent   = planning_agent
        self.steps_agent      = steps_agent  # Fallback para modo legado
        self.correction_agent = correction_agent
        self.llm              = llm
        self.max_attempts     = max_attempts
        self.docker_timeout   = docker_timeout
        self.llm_timeout      = llm_timeout
        self.dry_run          = dry_run
        self.use_diffs        = use_diffs
        self.use_specialized_agents = use_specialized_agents
        self.use_rag          = use_rag  # NOVO
        self.correction_mode  = correction_mode

        # NOVO: LanguageRouter para agentes especializados
        self.language_router = LanguageRouter()
        self.workflow_backend = "langgraph"
        self.workflow_checkpointer = InMemorySaver()
        self.workflow_store = InMemoryStore()
        self.workflow_thread_id: Optional[str] = None
        self.workflow_store_backend = type(self.workflow_store).__name__
        
        # Métricas de uso de diffs vs regeneração completa
        self.diff_stats = {
            "diff_attempts": 0,
            "diff_successes": 0,
            "diff_failures": 0,
            "fallback_to_full": 0,
            "diff_skipped": 0,
            "diff_no_op": 0,
        }

        self.strategy_stats = {
            "search_replace": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
            "json_diff": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
            "full_regeneration": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
        }
        
        # NOVO: Salvar trajetórias completas
        self.trajectory_saver = TrajectorySaver()
        
        # NOVO: Armazena info do modelo atual para salvar trajetórias
        self.current_model_name: Optional[str] = None
        self.current_provider: Optional[str] = None
        self.current_run_id: Optional[str] = None
        self.current_rag_mode: str = "rag_off"
        self.workflow = self._build_workflow()
        
        # NOVO: RAG Manager (lazy initialization)
        self._rag_manager = None
        if self.use_rag:
            try:
                from src.rag.rag_manager import RAGManager
                self._rag_manager = RAGManager(enabled=True)
                self._rag_manager.initialize()
            except Exception as e:
                log.warning(f"⚠️  Falha ao inicializar RAG: {e}")
                log.warning(f"   Continuando sem RAG...")
                self.use_rag = False
    
    def set_model_name(self, model_name: str) -> None:
        """Define o modelo atual sendo usado (para salvar trajetórias)."""
        self.current_model_name = model_name

    def set_execution_context(
        self,
        model_name: str,
        provider: str,
        run_id: str,
        rag_enabled: bool,
    ) -> None:
        self.current_model_name = model_name
        self.current_provider = provider
        self.current_run_id = run_id
        self.current_rag_mode = "rag_on" if rag_enabled else "rag_off"

    def _build_workflow(self):
        workflow = StateGraph(PipelineState)
        workflow.add_node("plan", self._graph_plan_node)
        workflow.add_node("run_attempt", self._graph_run_attempt_node)
        workflow.add_node("finish", self._graph_finish_node)
        workflow.add_edge(START, "plan")
        workflow.add_edge("finish", END)
        return workflow.compile(
            checkpointer=self.workflow_checkpointer,
            store=self.workflow_store,
            name="BrinAIPipeline",
        )

    def get_workflow_runtime_summary(self) -> dict[str, Any]:
        """Metadados do workflow LangGraph usado na orquestração."""
        return {
            "backend": self.workflow_backend,
            "graph_class": type(self.workflow).__name__,
            "state_schema": PipelineState.__name__,
            "nodes": ["plan", "run_attempt", "finish"],
            "checkpointer_enabled": self.workflow_checkpointer is not None,
            "store_backend": self.workflow_store_backend,
            "thread_id": self.workflow_thread_id,
        }

    def _build_initial_state(self, snapshot: dict, result: dict[str, Any], thread_id: str) -> PipelineState:
        return {
            "thread_id": thread_id,
            "snapshot": snapshot,
            "repo": snapshot.get("repository", "unknown"),
            "lang": snapshot.get("language", "?"),
            "snapshot_path": snapshot.get("snapshot_path", ""),
            "result": result,
            "current_code": None,
            "error_log": None,
            "last_error_category": None,
            "consecutive_same_error": 0,
            "final_effectiveness": None,
            "original_code": self._extract_original_code(snapshot),
            "attempt": 0,
            "status": "ready",
        }

    @staticmethod
    def _new_workflow_thread_id(repo: str, scenario_name: Optional[str]) -> str:
        def _slug(value: str, fallback: str) -> str:
            cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in (value or ""))
            while "--" in cleaned:
                cleaned = cleaned.replace("--", "-")
            cleaned = cleaned.strip("-")
            return (cleaned or fallback)[:40]

        return f"{_slug(repo, 'repo')}-{_slug(scenario_name or '', 'scenario')}-{uuid4().hex[:10]}"

    @staticmethod
    def _repo_history_namespace(repo: str) -> tuple[str, str, str]:
        return ("brin-ai", "repo-history", repo or "unknown")

    @staticmethod
    def _serialize_attempt_record(record: AttemptRecord) -> dict[str, Any]:
        return {
            "attempt": record.attempt,
            "phase": record.phase,
            "code": record.code,
            "error_log": record.error_log,
            "elapsed_s": record.elapsed_s,
            "correction_strategy": record.correction_strategy,
            "failure_reason": record.failure_reason,
            "primary_blocker": record.primary_blocker,
            "timestamp": record.timestamp,
        }

    @staticmethod
    def _deserialize_attempt_record(payload: dict[str, Any]) -> AttemptRecord:
        error_log = str(payload.get("error_log") or "")
        return AttemptRecord(
            attempt=int(payload.get("attempt", 0) or 0),
            phase=str(payload.get("phase") or "unknown"),
            code=str(payload.get("code") or ""),
            error_log=error_log,
            analysis=ErrorAnalysis(error_log),
            elapsed_s=int(payload.get("elapsed_s", 0) or 0),
            correction_strategy=payload.get("correction_strategy"),
            failure_reason=payload.get("failure_reason"),
            primary_blocker=payload.get("primary_blocker"),
            timestamp=str(payload.get("timestamp") or datetime.now().isoformat()),
        )

    @classmethod
    def _serialize_error_history(cls, history: ErrorHistory) -> list[dict[str, Any]]:
        return [cls._serialize_attempt_record(record) for record in history.records]

    @classmethod
    def _deserialize_error_history(cls, payload: Optional[list[dict[str, Any]]]) -> ErrorHistory:
        history = ErrorHistory()
        for item in payload or []:
            if not isinstance(item, dict):
                continue
            history.add(cls._deserialize_attempt_record(item))
        return history

    @staticmethod
    def _serialize_project_info(project_info: ProjectInfo) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for key, value in project_info.__dict__.items():
            payload[key] = str(value) if isinstance(value, Path) else value
        return payload

    @staticmethod
    def _deserialize_project_info(payload: dict[str, Any]) -> ProjectInfo:
        language = str(payload.get("language") or "unknown")
        snapshot_path = str(payload.get("snapshot_path") or ".")
        project_info = ProjectInfo(language, snapshot_path)
        for key, value in payload.items():
            setattr(project_info, key, Path(value) if key == "snapshot_path" else value)
        return project_info

    @classmethod
    def _serialize_plan(cls, plan: ExecutionPlan) -> dict[str, Any]:
        return {
            "repository": plan.repository,
            "language": plan.language,
            "snapshot_path": plan.snapshot_path,
            "target_file": plan.target_file,
            "file_extension": plan.file_extension,
            "feature_content": plan.feature_content,
            "scenario_name": plan.scenario_name,
            "project_info": cls._serialize_project_info(plan.project_info),
            "steps_to_implement": list(plan.steps_to_implement or []),
            "lang_context": plan.lang_context,
            "deps_context": plan.deps_context,
            "system_code_summary": plan.system_code_summary,
            "build_file_summary": plan.build_file_summary,
            "strategy": plan.strategy,
            "warnings": list(plan.warnings or []),
            "docker_commands": list(plan.docker_commands or []),
            "project_knowledge": asdict(plan.project_knowledge) if plan.project_knowledge else None,
            "raw_snapshot": dict(plan.raw_snapshot or {}),
            "rag_enabled": bool(plan.rag_enabled),
            "memory_context": getattr(plan, "memory_context", "") or "",
            "codebase_context": getattr(plan, "codebase_context", "") or "",
        }

    @classmethod
    def _deserialize_plan(cls, payload: dict[str, Any]) -> ExecutionPlan:
        project_knowledge_payload = payload.get("project_knowledge")
        project_knowledge = (
            ProjectKnowledge(**project_knowledge_payload)
            if isinstance(project_knowledge_payload, dict)
            else None
        )
        return ExecutionPlan(
            repository=str(payload.get("repository") or "unknown"),
            language=str(payload.get("language") or "unknown"),
            snapshot_path=str(payload.get("snapshot_path") or ""),
            target_file=str(payload.get("target_file") or ""),
            file_extension=str(payload.get("file_extension") or ""),
            feature_content=str(payload.get("feature_content") or ""),
            scenario_name=str(payload.get("scenario_name") or ""),
            project_info=cls._deserialize_project_info(payload.get("project_info") or {}),
            steps_to_implement=list(payload.get("steps_to_implement") or []),
            lang_context=str(payload.get("lang_context") or ""),
            deps_context=str(payload.get("deps_context") or ""),
            system_code_summary=str(payload.get("system_code_summary") or ""),
            build_file_summary=str(payload.get("build_file_summary") or ""),
            strategy=str(payload.get("strategy") or ""),
            warnings=list(payload.get("warnings") or []),
            docker_commands=list(payload.get("docker_commands") or []),
            project_knowledge=project_knowledge,
            raw_snapshot=dict(payload.get("raw_snapshot") or {}),
            rag_enabled=bool(payload.get("rag_enabled", False)),
            memory_context=str(payload.get("memory_context") or ""),
            codebase_context=str(payload.get("codebase_context") or ""),
        )

    @staticmethod
    def _build_repo_memory_context(repo_history: ErrorHistory) -> str:
        if repo_history.attempt_count == 0:
            return ""
        compact = repo_history.format_hints_compact().strip()
        if compact:
            return compact
        return repo_history.format_deduplicated_summary(max_chars=900)

    @staticmethod
    def _code_snapshot(code: Optional[str]) -> dict[str, Any]:
        text = code or ""
        return {
            "lines": len(text.splitlines()),
            "chars": len(text),
            "sha1_12": hashlib.sha1(text.encode("utf-8")).hexdigest()[:12] if text else "",
        }

    @staticmethod
    def _summarize_prompt_artifacts(prompt_artifacts: list[dict[str, Any]]) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        by_role: dict[str, int] = {}
        modes: dict[str, int] = {}
        response_chars_total = 0

        for artifact in prompt_artifacts or []:
            kind = str(artifact.get("kind") or "unknown")
            role = str(artifact.get("role") or "unknown")
            mode = str((artifact.get("metadata") or {}).get("mode") or "")
            by_kind[kind] = by_kind.get(kind, 0) + 1
            by_role[role] = by_role.get(role, 0) + 1
            if mode:
                modes[mode] = modes.get(mode, 0) + 1
            response_chars_total += int(artifact.get("response_chars", 0) or 0)

        return {
            "count": len(prompt_artifacts or []),
            "by_kind": by_kind,
            "by_role": by_role,
            "modes": modes,
            "response_chars_total": response_chars_total,
            "llm_cost": summarize_prompt_artifact_costs(
                prompt_artifacts or [],
                include_transactions=False,
            ),
        }

    @staticmethod
    def _build_llm_trace(prompt_artifacts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        trace: list[dict[str, Any]] = []
        for artifact in prompt_artifacts or []:
            if not isinstance(artifact, dict):
                continue
            response_text = artifact.get("response_text")
            if response_text is None:
                response_text = ""
            trace.append(
                {
                    "artifact_id": artifact.get("artifact_id"),
                    "timestamp": artifact.get("timestamp"),
                    "role": artifact.get("role"),
                    "agent_name": artifact.get("agent_name"),
                    "kind": artifact.get("kind"),
                    "prompt": {
                        "system": artifact.get("system_prompt") or "",
                        "user": artifact.get("user_prompt") or "",
                        "prefill": artifact.get("prefill") or "",
                    },
                    "response": {
                        "text": str(response_text),
                        "chars": int(artifact.get("response_chars", 0) or 0),
                        "metadata": dict(artifact.get("response_metadata") or {}),
                        "llm_usage": dict(artifact.get("llm_usage") or {}),
                        "cost": dict(artifact.get("cost") or {}),
                    },
                    "metadata": dict(artifact.get("metadata") or {}),
                    "tool_results": dict(artifact.get("tool_results") or {}),
                }
            )
        return trace

    @classmethod
    def _build_result_trace(cls, result: dict[str, Any]) -> dict[str, Any]:
        planning_prompt_artifacts = result.get("planning_prompt_artifacts") or []
        attempts_trace: list[dict[str, Any]] = []
        for attempt in result.get("attempts_log") or []:
            if not isinstance(attempt, dict):
                continue
            llm_trace = attempt.get("llm_trace")
            if not isinstance(llm_trace, list):
                llm_trace = cls._build_llm_trace(attempt.get("prompt_artifacts") or [])
            attempts_trace.append(
                {
                    "attempt": attempt.get("attempt"),
                    "phase": attempt.get("phase"),
                    "correction_strategy": attempt.get("correction_strategy"),
                    "passed": attempt.get("passed"),
                    "failure_reason": attempt.get("failure_reason"),
                    "error": attempt.get("error"),
                    "replay": attempt.get("replay"),
                    "llm_cost": attempt.get("llm_cost")
                    or summarize_prompt_artifact_costs(
                        attempt.get("prompt_artifacts") or [],
                        include_transactions=True,
                    ),
                    "llm_trace": llm_trace,
                }
            )

        planning_stage = result.get("planning_stage") or {}
        planning_llm_trace = planning_stage.get("llm_trace")
        if not isinstance(planning_llm_trace, list):
            planning_llm_trace = cls._build_llm_trace(planning_prompt_artifacts)

        return {
            "planning": {
                "llm_trace": planning_llm_trace,
                "agent_tools": result.get("planning_agent_tools"),
                "llm_cost": planning_stage.get("llm_cost")
                or summarize_prompt_artifact_costs(
                    planning_prompt_artifacts,
                    include_transactions=True,
                ),
            },
            "trajectory": attempts_trace,
        }

    @staticmethod
    def _summarize_patch_ranking(patch_ranking: Optional[list[dict[str, Any]]]) -> Optional[dict[str, Any]]:
        if not patch_ranking:
            return None

        top_candidates = []
        for candidate in patch_ranking[:3]:
            gate_result = candidate.get("gate_result") or {}
            top_candidates.append({
                "strategy": candidate.get("strategy"),
                "total_score": candidate.get("total_score"),
                "similarity": candidate.get("similarity"),
                "changed_lines": candidate.get("changed_lines"),
                "primary_blocker": gate_result.get("primary_blocker"),
                "auto_fixes_applied": gate_result.get("auto_fixes_applied") or [],
            })

        selected = patch_ranking[0]
        return {
            "candidate_count": len(patch_ranking),
            "selected_strategy": selected.get("strategy"),
            "selected_score": selected.get("total_score"),
            "selected_primary_blocker": (selected.get("gate_result") or {}).get("primary_blocker"),
            "top_candidates": top_candidates,
        }

    @staticmethod
    def _summarize_agent_observability(agent_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        summary: list[dict[str, Any]] = []
        for item in agent_tools or []:
            tool_runtime = item.get("tool_runtime") or {}
            memory_summary = item.get("memory_summary") or {"enabled": False}
            context_resets = item.get("context_resets") or {"reset_count": 0, "events": []}
            summary.append({
                "role": item.get("role"),
                "agent_name": item.get("agent_name"),
                "tool_calls": tool_runtime.get("total_calls", 0),
                "unique_tools": tool_runtime.get("unique_tools", []),
                "memory_enabled": memory_summary.get("enabled", False),
                "memory_backend": memory_summary.get("backend"),
                "context_reset_count": context_resets.get("reset_count", 0),
                "context_reset_reasons": [
                    event.get("reason")
                    for event in context_resets.get("events", [])
                    if isinstance(event, dict) and event.get("reason")
                ],
            })
        return summary

    def _build_attempt_control(
        self,
        *,
        attempt: int,
        phase: str,
        attempt_strategy: Optional[str],
        plan: ExecutionPlan,
        previous_code: Optional[str],
        current_code: Optional[str],
        local_history: ErrorHistory,
        repo_history: ErrorHistory,
        merged_history: ErrorHistory,
        prompt_artifacts: list[dict[str, Any]],
        agent_tools: list[dict[str, Any]],
        patch_ranking: Optional[list[dict[str, Any]]],
        gate_result: Optional[dict[str, Any]] = None,
        execution_outcome: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        recent_outcomes = []
        for record in merged_history.records[-4:]:
            recent_outcomes.append({
                "attempt": record.attempt,
                "phase": record.phase,
                "strategy": record.correction_strategy or record.phase,
                "outcome": (
                    record.failure_reason
                    or record.primary_blocker
                    or record.analysis.primary_category
                    or "unknown"
                ),
            })

        gate_summary = None
        if gate_result:
            gate_summary = {
                "should_skip_docker": gate_result.get("should_skip_docker"),
                "primary_blocker": gate_result.get("primary_blocker"),
                "code_changed": gate_result.get("code_changed"),
                "auto_fixes_applied": gate_result.get("auto_fixes_applied") or [],
                "stages": [
                    {
                        "name": stage.get("name"),
                        "passed": stage.get("passed"),
                        "blocking": stage.get("blocking"),
                        "errors": stage.get("errors"),
                        "warnings": stage.get("warnings"),
                    }
                    for stage in gate_result.get("stages", [])
                ],
            }

        return {
            "attempt": attempt,
            "phase": phase,
            "selected_strategy": attempt_strategy,
            "expected_steps": len(plan.steps_to_implement or []),
            "input_code": self._code_snapshot(previous_code),
            "output_code": self._code_snapshot(current_code),
            "history_context": {
                "repo_attempts": repo_history.attempt_count,
                "local_attempts": local_history.attempt_count,
                "merged_attempts": merged_history.attempt_count,
                "plan_memory_context_chars": len(getattr(plan, "memory_context", "") or ""),
                "plan_memory_context_preview": (getattr(plan, "memory_context", "") or "")[:240],
                "recent_outcomes": recent_outcomes,
            },
            "prompt_context": self._summarize_prompt_artifacts(prompt_artifacts),
            "agent_observability": self._summarize_agent_observability(agent_tools),
            "patch_selection": self._summarize_patch_ranking(patch_ranking),
            "pre_execution_gate": gate_summary,
            "execution_outcome": execution_outcome or {},
        }

    def _save_attempt_trajectory_snapshot(
        self,
        *,
        repo: str,
        snapshot: dict[str, Any],
        lang: str,
        attempt: int,
        phase: str,
        plan: ExecutionPlan,
        current_code: str,
        previous_code: Optional[str],
        local_history: ErrorHistory,
        repo_history: ErrorHistory,
        merged_history: ErrorHistory,
        attempt_strategy: Optional[str],
        attempt_agent_tools: list[dict[str, Any]],
        attempt_prompt_artifacts: list[dict[str, Any]],
        patch_ranking: Optional[list[dict[str, Any]]],
        attempt_replay: Optional[dict[str, Any]],
        gate_result: Optional[dict[str, Any]] = None,
        execution_outcome: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        trajectory_model = self._trajectory_model_name()
        if not trajectory_model:
            return attempt_replay

        file_ext = Path(plan.target_file).suffix
        replay_manifest = dict(
            attempt_replay
            or self._build_replay_manifest(
                repository=repo,
                language=lang,
                scenario_name=snapshot.get("scenario_name", "unknown"),
                snapshot_path=plan.snapshot_path,
                target_file=plan.target_file,
                attempt=attempt,
                phase=phase,
                file_extension=file_ext,
            )
        )
        try:
            attempt_path = self.trajectory_saver.save_attempt(
                model_name=trajectory_model,
                repository=repo,
                scenario_name=snapshot.get("scenario_name", "unknown"),
                language=lang,
                attempt=attempt,
                phase=phase,
                code=current_code,
                file_extension=file_ext,
                metadata={
                    "target_file": plan.target_file,
                    "timestamp": datetime.now().isoformat(),
                    "code_lines": len(current_code.splitlines()),
                    "code_chars": len(current_code),
                    "agent_tools": attempt_agent_tools,
                    "prompt_artifacts": attempt_prompt_artifacts,
                    "llm_trace": self._build_llm_trace(attempt_prompt_artifacts),
                    "llm_cost": summarize_prompt_artifact_costs(
                        attempt_prompt_artifacts,
                        include_transactions=True,
                    ),
                    "pre_execution_gate": gate_result,
                    "trajectory_control": self._build_attempt_control(
                        attempt=attempt,
                        phase=phase,
                        attempt_strategy=attempt_strategy,
                        plan=plan,
                        previous_code=previous_code,
                        current_code=current_code,
                        local_history=local_history,
                        repo_history=repo_history,
                        merged_history=merged_history,
                        prompt_artifacts=attempt_prompt_artifacts,
                        agent_tools=attempt_agent_tools,
                        patch_ranking=patch_ranking,
                        gate_result=gate_result,
                        execution_outcome=execution_outcome,
                    ),
                    "execution_outcome": execution_outcome or {},
                    "replay": replay_manifest,
                },
            )
            replay_manifest["code_path"] = str(attempt_path)
            return replay_manifest
        except Exception as save_error:
            log.warning(f"  ⚠️  Falha ao atualizar trajetória da tentativa {attempt}: {save_error}")
            return replay_manifest

    def _load_repo_history(self, store: Any, repo: str, *, limit: int = 25) -> ErrorHistory:
        history = ErrorHistory()
        if store is None:
            return history

        items = store.search(self._repo_history_namespace(repo), limit=limit)
        sorted_items = sorted(
            items,
            key=lambda item: (getattr(item, "updated_at", "") or "", getattr(item, "key", "") or ""),
        )
        for item in sorted_items[-limit:]:
            value = getattr(item, "value", {}) or {}
            if value.get("kind") != "failure_attempt":
                continue
            record_payload = value.get("record")
            if isinstance(record_payload, dict):
                history.add(self._deserialize_attempt_record(record_payload))
        return history

    def _remember_repo_failure(
        self,
        store: Any,
        repo: str,
        lang: str,
        scenario_name: Optional[str],
        record: AttemptRecord,
    ) -> None:
        if store is None:
            return
        store.put(
            self._repo_history_namespace(repo),
            f"{record.timestamp}-{record.attempt:02d}-{uuid4().hex[:6]}",
            {
                "kind": "failure_attempt",
                "repository": repo,
                "language": lang,
                "scenario_name": scenario_name,
                "record": self._serialize_attempt_record(record),
            },
        )

    def _graph_plan_node(
        self,
        state: PipelineState,
        runtime: Runtime[Any],
    ) -> Command[Literal["run_attempt", "finish"]]:
        snapshot = state["snapshot"]
        repo = state["repo"]
        result = state["result"]

        # Isola a memória de cada agente pelo identificador único do snapshot,
        # impedindo que contexto do snapshot N-1 vaze para o snapshot N via InMemorySaver.
        _tid = f"{repo}-{(snapshot or {}).get('scenario_name', 'default')}"
        self.planning_agent.set_thread_id(f"{_tid}-planning")
        self.steps_agent.set_thread_id(f"{_tid}-steps")
        self.correction_agent.set_thread_id(f"{_tid}-correction")

        self._reset_agent_tool_runtime(self.planning_agent)
        try:
            plan = self.planning_agent.plan(snapshot)
        except Exception as e:
            planning_tools = self._consume_agent_tool_trace(
                role="planning",
                agent=self.planning_agent,
            )
            planning_prompts = self._consume_agent_prompt_artifacts(
                role="planning",
                agent=self.planning_agent,
            )
            result["planning_agent_tools"] = planning_tools
            result["planning_prompt_artifacts"] = planning_prompts
            result["planning_stage"] = {
                "agent_tools": planning_tools,
                "prompt_artifacts": planning_prompts,
                "llm_trace": self._build_llm_trace(planning_prompts),
                "llm_cost": summarize_prompt_artifact_costs(
                    planning_prompts,
                    include_transactions=True,
                ),
            }
            log.error(f"  ❌ PlanningAgent falhou: {e}")
            result["error"] = f"PlanningAgent falhou: {e}"
            return Command(
                update={
                    "result": result,
                    "status": "planning_failed",
                },
                goto="finish",
            )

        planning_tools = self._consume_agent_tool_trace(
            role="planning",
            agent=self.planning_agent,
        )
        planning_prompts = self._consume_agent_prompt_artifacts(
            role="planning",
            agent=self.planning_agent,
        )
        result["planning_agent_tools"] = planning_tools
        result["planning_prompt_artifacts"] = planning_prompts
        result["planning_stage"] = {
            "agent_tools": planning_tools,
            "prompt_artifacts": planning_prompts,
            "llm_trace": self._build_llm_trace(planning_prompts),
            "llm_cost": summarize_prompt_artifact_costs(
                planning_prompts,
                include_transactions=True,
            ),
        }
        result["target_file"] = plan.target_file
        repo_history = self._load_repo_history(runtime.store, repo)
        plan.memory_context = self._build_repo_memory_context(repo_history)
        plan.rag_enabled = self.use_rag
        log.info(f"    💾 Arquivo alvo: {plan.target_file}")

        feature_domain = "general"
        if self.use_rag:
            try:
                feature_domain = infer_domain_from_feature(plan.feature_content)
                log.info(f"    🏷️  Domain detectado: {feature_domain}")
            except Exception as e:
                log.warning(f"    ⚠️  Domain inference falhou, usando 'general': {e}")

        result["feature_domain"] = feature_domain

        return Command(
            update={
                "result": result,
                "plan_payload": self._serialize_plan(plan),
                "feature_domain": feature_domain,
                "local_history_payload": [],
                "repo_history_payload": self._serialize_error_history(repo_history),
                "status": "planned",
            },
            goto="run_attempt",
        )

    def _graph_finish_node(self, state: PipelineState) -> dict[str, Any]:
        return {"status": state.get("status", "finished")}

    def run(self, snapshot: dict) -> dict:
        """Executa o pipeline completo para um snapshot via workflow LangGraph."""
        repo = snapshot.get("repository", "unknown")
        lang = snapshot.get("language", "?")
        snapshot_path = snapshot.get("snapshot_path", "")

        log.info(f"\n{'═'*70}")
        log.info(f"🤖  {repo}  [{lang}]")
        if self.current_model_name:
            log.info(f"    🔮 Modelo: {self.current_model_name}")
        if self.current_provider:
            log.info(f"    🏭 Provider: {self.current_provider}")
        if self.current_run_id:
            log.info(f"    🧪 Run ID: {self.current_run_id} ({self.current_rag_mode})")
        log.info(f"    📁 {snapshot_path}")
        log.info(f"    🎯 Cenário: {snapshot.get('scenario_name', '?')}")
        log.info(f"    🔁 Máx. tentativas: {self.max_attempts}")
        log.info(f"    🕸️  Workflow: {self.get_workflow_runtime_summary()['graph_class']}")
        if self.current_model_name:
            safe_model_name = f"{self.current_model_name}_{self.current_rag_mode}".replace(':', '_')
            log.info(f"    💾 Trajetória: output/trajectories/{safe_model_name}/{repo.replace('/', '_')}/")
        log.info(f"{'═'*70}")

        result: dict = {
            "repository": repo,
            "language": lang,
            "snapshot_path": snapshot_path,
            "scenario_name": snapshot.get("scenario_name"),
            "success": False,
            "attempts": 0,
            "attempts_log": [],
            "final_code": None,
            "cucumber_metrics": None,
            "effectiveness": None,
            "run_id": self.current_run_id,
            "model_name": self.current_model_name,
            "provider": self.current_provider,
            "rag_enabled": self.use_rag,
            "rag_mode": self.current_rag_mode,
            "correction_mode": self.correction_mode,
            "all_steps_passed": False,
            "has_undefined_steps": False,
            "has_failed_steps": False,
            "scenarios_passed": 0,
            "scenarios_total": 0,
            "steps_passed": 0,
            "steps_total": 0,
            "started_at": datetime.now().isoformat(),
            "finished_at": None,
            "error": None,
            "planning_agent_tools": None,
            "planning_prompt_artifacts": [],
            "planning_stage": None,
        }

        self.diff_stats = {
            "diff_attempts": 0,
            "diff_successes": 0,
            "diff_failures": 0,
            "fallback_to_full": 0,
            "diff_skipped": 0,
            "diff_no_op": 0,
        }
        self.strategy_stats = {
            "search_replace": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
            "json_diff": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
            "full_regeneration": {"attempts": 0, "applied": 0, "selected": 0, "failures": 0, "no_op": 0, "parse_failures": 0},
        }

        self.workflow_thread_id = self._new_workflow_thread_id(repo, snapshot.get("scenario_name"))
        final_state = self.workflow.invoke(
            self._build_initial_state(snapshot, result, self.workflow_thread_id),
            config={"configurable": {"thread_id": self.workflow_thread_id}},
        )
        return self._finalize_result_from_state(final_state)

    def _graph_run_attempt_node(
        self,
        state: PipelineState,
        runtime: Runtime[Any],
    ) -> Command[Literal["run_attempt", "finish"]]:
        snapshot = state["snapshot"]
        repo = state["repo"]
        lang = state["lang"]
        snapshot_path = state["snapshot_path"]
        result = state["result"]
        plan = self._deserialize_plan(state["plan_payload"])
        feature_domain = state["feature_domain"]
        local_history = self._deserialize_error_history(state.get("local_history_payload"))
        repo_history = self._deserialize_error_history(state.get("repo_history_payload"))
        current_code = state.get("current_code")
        error_log = state.get("error_log")
        last_error_category = state.get("last_error_category")
        consecutive_same_error = int(state.get("consecutive_same_error", 0) or 0)
        original_code = state.get("original_code")

        attempt = int(state.get("attempt", 0) or 0) + 1
        if attempt > self.max_attempts:
            return Command(update={"status": "exhausted"}, goto="finish")

        def finish_or_retry(**updates: Any) -> Command[Literal["run_attempt", "finish"]]:
            goto: Literal["run_attempt", "finish"] = "run_attempt" if attempt < self.max_attempts else "finish"
            updates.setdefault("attempt", attempt)
            updates.setdefault("result", result)
            updates.setdefault("current_code", current_code)
            updates.setdefault("error_log", error_log)
            updates.setdefault("last_error_category", last_error_category)
            updates.setdefault("consecutive_same_error", consecutive_same_error)
            updates.setdefault("local_history_payload", self._serialize_error_history(local_history))
            updates.setdefault("repo_history_payload", self._serialize_error_history(repo_history))
            updates.setdefault("status", "retry" if goto == "run_attempt" else "exhausted")
            return Command(update=updates, goto=goto)

        result["attempts"] = attempt
        attempt_start = datetime.now()
        phase = "geração" if attempt == 1 else "correção"
        attempt_strategy = "generation" if attempt == 1 else "full_regeneration"
        patch_ranking: Optional[list[dict[str, Any]]] = None
        attempt_replay: Optional[dict[str, Any]] = None
        attempt_agent_tools: list[dict[str, Any]] = []
        attempt_prompt_artifacts: list[dict[str, Any]] = []
        previous_code = current_code or ""

        force_regen = (attempt > 1 and consecutive_same_error >= 2)
        if force_regen:
            log.warning(f"\n  ⚠️  Ciclo detectado — mesmo erro por {consecutive_same_error} tentativas. Forçando regeneração.")
            consecutive_same_error = 0
            phase = "regeneração"

        log.info(f"\n  ┌─ Tentativa {attempt}/{self.max_attempts} [{phase}] {'─'*40}")

        try:
            if attempt == 1 or force_regen:
                merged_history = self._merge_histories(repo_history, local_history)
                rag_context = None
                if self.use_rag and self._rag_manager:
                    try:
                        if force_regen and error_log:
                            # Force-regen ocorre após ciclo de erros: exemplos de correção
                            # são mais relevantes do que exemplos de geração limpa.
                            rag_context = self._rag_manager.get_context_for_correction(
                                error_log=error_log,
                                current_code=current_code or "",
                                language=plan.language,
                                top_k=3,
                            )
                            if rag_context:
                                log.info(f"    📚 RAG (correção/regen): {len(rag_context)} chars")
                        else:
                            rag_context = self._rag_manager.get_context_for_step_generation(
                                feature_content=plan.feature_content,
                                steps_to_implement=plan.steps_to_implement,
                                language=plan.language,
                                top_k=3,
                                domain=feature_domain,
                            )
                            if rag_context:
                                log.info(f"    📚 RAG: {len(rag_context)} chars (domain={feature_domain})")
                    except Exception as e:
                        log.warning(f"    ⚠️  RAG falhou: {e}")

                attempt_strategy = "generation" if attempt == 1 else "full_regeneration"
                if self.use_specialized_agents:
                    try:
                        specialized_agent = self.language_router.route(plan, self.llm)
                        specialized_agent.set_thread_id(
                            f"{repo}-{(snapshot or {}).get('scenario_name', 'default')}-steps"
                        )
                        log.info(f"    🎯 Usando agente especializado: {specialized_agent.__class__.__name__}")
                        self._reset_agent_tool_runtime(specialized_agent)
                        try:
                            current_code = specialized_agent.generate(plan, rag_context=rag_context)
                        finally:
                            attempt_agent_tools.append(
                                self._consume_agent_tool_trace(
                                    role="generation",
                                    agent=specialized_agent,
                                )
                            )
                            attempt_prompt_artifacts.extend(
                                self._consume_agent_prompt_artifacts(
                                    role="generation",
                                    agent=specialized_agent,
                                )
                            )
                    except Exception as e:
                        import traceback
                        log.warning(f"    ⚠️  Agente especializado falhou: {e}")
                        log.debug(f"    📋 Traceback completo:\n{traceback.format_exc()}")
                        log.info(f"    🔄 Fallback para StepsAgent genérico")
                        self._reset_agent_tool_runtime(self.steps_agent)
                        try:
                            current_code = self.steps_agent.generate(plan, rag_context=rag_context)
                        finally:
                            attempt_agent_tools.append(
                                self._consume_agent_tool_trace(
                                    role="generation_fallback",
                                    agent=self.steps_agent,
                                )
                            )
                            attempt_prompt_artifacts.extend(
                                self._consume_agent_prompt_artifacts(
                                    role="generation_fallback",
                                    agent=self.steps_agent,
                                )
                            )
                else:
                    self._reset_agent_tool_runtime(self.steps_agent)
                    try:
                        current_code = self.steps_agent.generate(plan, rag_context=rag_context)
                    finally:
                        attempt_agent_tools.append(
                            self._consume_agent_tool_trace(
                                role="generation",
                                agent=self.steps_agent,
                            )
                        )
                        attempt_prompt_artifacts.extend(
                            self._consume_agent_prompt_artifacts(
                                role="generation",
                                agent=self.steps_agent,
                            )
                        )
            else:
                merged_history = self._merge_histories(repo_history, local_history)
                attempt_strategy = "full_regeneration"
                rag_context = None
                if self.use_rag and self._rag_manager and error_log:
                    try:
                        rag_context = self._rag_manager.get_context_for_correction(
                            error_log=error_log,
                            current_code=current_code or "",
                            language=plan.language,
                            top_k=2,
                        )
                        if rag_context:
                            log.info(f"    📚 RAG: {len(rag_context)} chars de exemplos de correção")
                    except Exception as e:
                        log.warning(f"    ⚠️  RAG correção falhou: {e}")

                error_category = (ErrorAnalysis(error_log or "").primary_category or "").lower()
                infra_only_categories = {
                    "docker_daemon_error",
                    "timeout_error",
                    "connection_refused",
                    "port_in_use",
                }
                if error_category in infra_only_categories:
                    log.info(
                        f"  ↪️  Erro de infraestrutura '{error_category}': "
                        "reexecutando sem mutar código."
                    )
                    attempt_strategy = "retry_execution"
                    correction_applied = True
                    strategies = []
                else:
                    correction_applied = False

                correction_trace_active = not correction_applied
                if correction_trace_active:
                    self._reset_agent_tool_runtime(self.correction_agent)
                try:
                    should_try_diffs = self._should_try_diffs_for_category(error_category)
                    if not correction_applied:
                        capabilities = getattr(self.llm, "_brin_capabilities", None)
                        supports_json_mode = (
                            bool(getattr(capabilities, "supports_json_mode", False))
                            if capabilities is not None
                            else True
                        )
                        prefer_search_replace = not supports_json_mode
                        pending_like_category = error_category in {
                            "pending_step",
                            "undefined_step",
                            "undefined_steps",
                            "undefined_steps_alt",
                        }

                        strategies: list[str]
                        if self.use_diffs and should_try_diffs:
                            if pending_like_category:
                                strategies = ["search_replace", "json_diff", "full_regeneration"]
                            elif prefer_search_replace:
                                strategies = ["search_replace", "full_regeneration"]
                                if self.correction_mode == "baseline_json_diff":
                                    log.info("  ↪️  Modelo sem JSON mode: usando SEARCH/REPLACE como padrão.")
                            elif self.correction_mode == "search_replace_first":
                                strategies = ["search_replace", "json_diff", "full_regeneration"]
                            else:
                                strategies = ["json_diff", "full_regeneration"]
                        else:
                            if self.use_diffs and not should_try_diffs:
                                category_label = error_category or "desconhecida"
                                log.info(
                                    f"  ↪️  Pulando patch incremental para categoria '{category_label}' "
                                    f"(usando regeneração completa)"
                                )
                                self.diff_stats["diff_skipped"] += 1
                                self.diff_stats["fallback_to_full"] += 1
                            strategies = ["full_regeneration"]

                    patch_candidates: list[PatchCandidate] = []

                    for strategy in strategies:
                        try:
                            if strategy == "search_replace":
                                self.strategy_stats["search_replace"]["attempts"] += 1
                                log.info("  🎯 Tentando correção SEARCH/REPLACE (CAT+EDIT)...")
                                edits = self.correction_agent.analyze_and_search_replace(
                                    plan=plan,
                                    current_code=previous_code,
                                    error_log=error_log or "",
                                    error_history=merged_history,
                                    rag_context=rag_context,
                                )
                                patched_code, summary = self.steps_agent.apply_correction(
                                    plan=plan,
                                    current_code=previous_code,
                                    search_replace_edits=edits,
                                    strict=False,
                                    return_summary=True,
                                )
                                if not summary.get("code_changed"):
                                    self.strategy_stats["search_replace"]["no_op"] += 1
                                    raise ValueError("SEARCH/REPLACE aplicado sem mudança real (no-op)")
                                self.strategy_stats["search_replace"]["applied"] += 1
                                patch_candidates.append(
                                    PatchCandidate(
                                        strategy="search_replace",
                                        code=patched_code,
                                        metadata={"summary": summary, "edits_count": len(edits)},
                                    )
                                )
                                continue

                            if strategy == "json_diff":
                                self.strategy_stats["json_diff"]["attempts"] += 1
                                self.diff_stats["diff_attempts"] += 1
                                log.info("  🎯 Tentando correção com JSON diffs...")
                                diffs = self.correction_agent.analyze_and_diff(
                                    plan=plan,
                                    current_code=previous_code,
                                    error_log=error_log or "",
                                    error_history=merged_history,
                                    rag_context=rag_context,
                                )
                                patched_code, summary = self.steps_agent.apply_correction(
                                    plan=plan,
                                    current_code=previous_code,
                                    diffs=diffs,
                                    strict=False,
                                    return_summary=True,
                                )
                                if not summary.get("code_changed"):
                                    self.strategy_stats["json_diff"]["no_op"] += 1
                                    self.diff_stats["diff_no_op"] += 1
                                    raise ValueError("JSON diff aplicado sem mudança real (no-op)")
                                self.strategy_stats["json_diff"]["applied"] += 1
                                self.diff_stats["diff_successes"] += 1
                                patch_candidates.append(
                                    PatchCandidate(
                                        strategy="json_diff",
                                        code=patched_code,
                                        metadata={"summary": summary, "diffs_count": len(diffs)},
                                    )
                                )
                                continue

                            self.strategy_stats["full_regeneration"]["attempts"] += 1
                            regenerated_code = self.correction_agent.correct(
                                plan=plan,
                                current_code=previous_code,
                                error_log=error_log or "",
                                error_history=merged_history,
                                rag_context=rag_context,
                            )
                            if regenerated_code.strip() == previous_code.strip():
                                self.strategy_stats["full_regeneration"]["no_op"] += 1
                            else:
                                self.strategy_stats["full_regeneration"]["applied"] += 1
                            patch_candidates.append(
                                PatchCandidate(
                                    strategy="full_regeneration",
                                    code=regenerated_code,
                                    metadata={"summary": {"code_changed": regenerated_code.strip() != previous_code.strip()}},
                                )
                            )
                            continue

                        except Exception as strategy_error:
                            if strategy == "search_replace":
                                self.strategy_stats["search_replace"]["failures"] += 1
                                self.strategy_stats["search_replace"]["parse_failures"] += 1
                                log.warning(f"  ⚠️  SEARCH/REPLACE falhou: {strategy_error}")
                            elif strategy == "json_diff":
                                self.strategy_stats["json_diff"]["failures"] += 1
                                self.strategy_stats["json_diff"]["parse_failures"] += 1
                                self.diff_stats["diff_failures"] += 1
                                self.diff_stats["fallback_to_full"] += 1
                                log.warning(f"  ⚠️  JSON diff falhou: {strategy_error}")
                            else:
                                self.strategy_stats["full_regeneration"]["failures"] += 1
                                log.warning(f"  ⚠️  Regeneração completa falhou: {strategy_error}")
                            continue
                        finally:
                            attempt_prompt_artifacts.extend(
                                self._consume_agent_prompt_artifacts(
                                    role=f"correction_{strategy}",
                                    agent=self.correction_agent,
                                )
                            )

                    if patch_candidates:
                        reranker_forbidden_modules = merged_history.all_missing_modules
                        ranked_candidates = rank_patch_candidates(
                            base_code=previous_code,
                            candidates=[
                                PatchCandidate(
                                    strategy=candidate.strategy,
                                    code=candidate.code,
                                    metadata={
                                        **candidate.metadata,
                                        "forbidden_modules": reranker_forbidden_modules,
                                    },
                                )
                                for candidate in patch_candidates
                            ],
                            language=lang,
                            expected_steps=plan.steps_to_implement,
                            file_extension=plan.file_extension,
                            error_log=error_log or "",
                            snapshot_path=snapshot_path,
                            target_file=plan.target_file,
                            scenario_name=plan.scenario_name,
                            enable_host_project_checks=True,
                        )
                        selected_candidate = ranked_candidates[0]
                        current_code = selected_candidate.code
                        attempt_strategy = selected_candidate.strategy
                        self.strategy_stats[attempt_strategy]["selected"] += 1
                        patch_ranking = [candidate.to_dict() for candidate in ranked_candidates[:3]]
                        correction_applied = True

                        log.info(
                            f"  🏁 Melhor candidato: {attempt_strategy} "
                            f"(score={selected_candidate.total_score:.2f}, "
                            f"similarity={selected_candidate.similarity:.3f})"
                        )
                        for alternative in ranked_candidates[1:3]:
                            log.info(f"     ↳ alternativa {alternative.strategy} score={alternative.total_score:.2f}")

                    if not correction_applied:
                        raise ValueError("Nenhuma estratégia de correção conseguiu gerar patch válido")
                finally:
                    if correction_trace_active:
                        attempt_agent_tools.append(
                            self._consume_agent_tool_trace(
                                role="correction",
                                agent=self.correction_agent,
                            )
                        )
        except Exception as e:
            elapsed = (datetime.now() - attempt_start).seconds
            log.error(f"  │  ❌ Agente falhou ({elapsed}s): {e}")
            result["attempts_log"].append({
                "attempt": attempt,
                "phase": phase,
                "error": str(e),
                "elapsed_s": elapsed,
                "correction_strategy": attempt_strategy,
                "failure_reason": "agent_error",
                "patch_ranking": patch_ranking,
                "agent_tools": attempt_agent_tools,
                "prompt_artifacts": attempt_prompt_artifacts,
                "llm_trace": self._build_llm_trace(attempt_prompt_artifacts),
                "llm_cost": summarize_prompt_artifact_costs(
                    attempt_prompt_artifacts,
                    include_transactions=True,
                ),
            })
            log.info(f"  └{'─'*60}")
            return finish_or_retry()

        try:
            current_code = sanitize_code_artifacts(current_code or "")
            if not current_code.strip():
                raise ValueError("Saída do agente vazia após sanitização")
            if contains_generation_artifacts(current_code):
                raise ValueError("Saída do agente contém marcadores/fences inválidos")
            Path(plan.target_file).parent.mkdir(parents=True, exist_ok=True)
            Path(plan.target_file).write_text(current_code, encoding="utf-8")
            log.info(f"  │  💾 Arquivo salvo: {plan.target_file}")
            attempt_replay = self._build_replay_manifest(
                repository=repo,
                language=lang,
                scenario_name=snapshot.get("scenario_name", "unknown"),
                snapshot_path=snapshot_path,
                target_file=plan.target_file,
                attempt=attempt,
                phase=phase,
                file_extension=Path(plan.target_file).suffix,
            )
        except Exception as e:
            log.error(f"  │  ❌ Erro ao salvar: {e}")
            result["attempts_log"].append({
                "attempt": attempt,
                "phase": phase,
                "error": str(e),
                "correction_strategy": attempt_strategy,
                "failure_reason": "write_error",
                "replay": attempt_replay,
                "agent_tools": attempt_agent_tools,
                "prompt_artifacts": attempt_prompt_artifacts,
                "llm_trace": self._build_llm_trace(attempt_prompt_artifacts),
                "llm_cost": summarize_prompt_artifact_costs(
                    attempt_prompt_artifacts,
                    include_transactions=True,
                ),
            })
            log.info(f"  └{'─'*60}")
            return finish_or_retry(current_code=current_code)

        log.info(f"  │  🔍 Executando gate pré-execução...")
        gate_result = run_pre_execution_gate(
            code=current_code,
            language=lang,
            expected_steps=plan.steps_to_implement,
            file_extension=plan.file_extension,
            snapshot_path=snapshot_path,
            target_file=plan.target_file,
            scenario_name=plan.scenario_name,
            audit_context={
                "run_id": self.current_run_id,
                "attempt": attempt,
                "repository": repo,
                "scenario_name": plan.scenario_name,
                "model_name": self.current_model_name,
                "provider": self.current_provider,
                "policy_scope": "pre_execution_gate",
            },
            enable_host_project_checks=True,
        )
        current_code = gate_result["final_code"]
        self._log_pre_execution_gate(gate_result)

        if gate_result["code_changed"]:
            Path(plan.target_file).write_text(current_code, encoding="utf-8")
            log.info(f"  │  💾 Código pós-gate salvo")

        compilation_metrics = gate_result["compilation"]
        attempt_effectiveness = init_effectiveness()
        attempt_effectiveness.update(compilation_metrics)

        if gate_result["should_skip_docker"]:
            gate_error_log = self._build_pre_execution_error_log(gate_result)
            elapsed = (datetime.now() - attempt_start).seconds
            gate_failure_reason = self._classify_pre_execution_failure_reason(gate_result["primary_blocker"])
            error_analysis = ErrorAnalysis(gate_error_log)
            record = AttemptRecord(
                attempt=attempt,
                phase="validation",
                code=current_code,
                error_log=gate_error_log,
                analysis=error_analysis,
                elapsed_s=elapsed,
                correction_strategy=attempt_strategy,
                failure_reason=gate_failure_reason,
                primary_blocker=gate_result["primary_blocker"],
            )
            local_history.add(record)
            repo_history.add(record)
            self._remember_repo_failure(
                runtime.store,
                repo,
                lang,
                snapshot.get("scenario_name"),
                record,
            )

            trajectory_model = self._trajectory_model_name()
            if trajectory_model:
                error_log_path = self.trajectory_saver.save_error_log(
                    model_name=trajectory_model,
                    repository=repo,
                    scenario_name=snapshot.get("scenario_name", "unknown"),
                    attempt=attempt,
                    error_log=gate_error_log,
                )
                if attempt_replay is None:
                    attempt_replay = self._build_replay_manifest(
                        repository=repo,
                        language=lang,
                        scenario_name=snapshot.get("scenario_name", "unknown"),
                        snapshot_path=snapshot_path,
                        target_file=plan.target_file,
                        attempt=attempt,
                        phase=phase,
                        file_extension=Path(plan.target_file).suffix,
                    )
                attempt_replay["error_log_path"] = str(error_log_path)

            execution_outcome = {
                "status": "pre_execution_blocked",
                "elapsed_s": elapsed,
                "failure_reason": gate_failure_reason,
                "error_category": error_analysis.primary_category,
            }
            attempt_replay = self._save_attempt_trajectory_snapshot(
                repo=repo,
                snapshot=snapshot,
                lang=lang,
                attempt=attempt,
                phase=phase,
                plan=plan,
                current_code=current_code,
                previous_code=previous_code,
                local_history=local_history,
                repo_history=repo_history,
                merged_history=self._merge_histories(repo_history, local_history),
                attempt_strategy=attempt_strategy,
                attempt_agent_tools=attempt_agent_tools,
                attempt_prompt_artifacts=attempt_prompt_artifacts,
                patch_ranking=patch_ranking,
                attempt_replay=attempt_replay,
                gate_result=gate_result,
                execution_outcome=execution_outcome,
            )
            trajectory_control = self._build_attempt_control(
                attempt=attempt,
                phase=phase,
                attempt_strategy=attempt_strategy,
                plan=plan,
                previous_code=previous_code,
                current_code=current_code,
                local_history=local_history,
                repo_history=repo_history,
                merged_history=self._merge_histories(repo_history, local_history),
                prompt_artifacts=attempt_prompt_artifacts,
                agent_tools=attempt_agent_tools,
                patch_ranking=patch_ranking,
                gate_result=gate_result,
                execution_outcome=execution_outcome,
            )

            result["attempts_log"].append({
                "attempt": attempt,
                "phase": phase,
                "correction_strategy": attempt_strategy,
                "elapsed_s": elapsed,
                "auto_fixes_applied": len(gate_result["auto_fixes_applied"]),
                "skipped_docker": True,
                "error": gate_result["blocking_reasons"][0]["message"] if gate_result["blocking_reasons"] else "Gate pré-execução falhou",
                "failure_reason": gate_failure_reason,
                "effectiveness": attempt_effectiveness,
                "pre_execution_gate": {
                    "primary_blocker": gate_result["primary_blocker"],
                    "stages": gate_result["stages"],
                    "blocking_reasons": gate_result["blocking_reasons"],
                },
                "patch_ranking": patch_ranking,
                "agent_tools": attempt_agent_tools,
                "prompt_artifacts": attempt_prompt_artifacts,
                "llm_trace": self._build_llm_trace(attempt_prompt_artifacts),
                "llm_cost": summarize_prompt_artifact_costs(
                    attempt_prompt_artifacts,
                    include_transactions=True,
                ),
                "trajectory_control": trajectory_control,
                "replay": attempt_replay,
                "error_analysis": {
                    "primary_category": error_analysis.primary_category,
                    "missing_modules": error_analysis.missing_modules,
                    "hints": error_analysis.hints[:5],
                } if error_analysis.categories else None,
                "log_tail": gate_error_log[-2000:],
            })

            log.info(f"  │  ⏭️  Pulando Docker — prosseguindo para correção...")
            log.info(f"  └{'─'*60}")

            error_log = gate_error_log
            current_category = gate_failure_reason or error_analysis.primary_category
            if current_category:
                if current_category == last_error_category:
                    consecutive_same_error += 1
                else:
                    consecutive_same_error = 1
                    last_error_category = current_category
            # Se a categoria for desconhecida, não altera o contador para evitar
            # ciclo de regenerações forçadas por falhas sem categorização.
            return finish_or_retry(
                current_code=current_code,
                error_log=error_log,
                last_error_category=last_error_category,
                consecutive_same_error=consecutive_same_error,
            )

        if self.dry_run:
            result["success"] = True
            result["final_code"] = current_code
            result["all_steps_passed"] = False
            result["has_undefined_steps"] = False
            result["has_failed_steps"] = False
            result["effectiveness"] = attempt_effectiveness
            execution_outcome = {
                "status": "dry_run",
                "elapsed_s": (datetime.now() - attempt_start).seconds,
            }
            attempt_replay = self._save_attempt_trajectory_snapshot(
                repo=repo,
                snapshot=snapshot,
                lang=lang,
                attempt=attempt,
                phase=phase,
                plan=plan,
                current_code=current_code,
                previous_code=previous_code,
                local_history=local_history,
                repo_history=repo_history,
                merged_history=self._merge_histories(repo_history, local_history),
                attempt_strategy=attempt_strategy,
                attempt_agent_tools=attempt_agent_tools,
                attempt_prompt_artifacts=attempt_prompt_artifacts,
                patch_ranking=patch_ranking,
                attempt_replay=attempt_replay,
                gate_result=gate_result,
                execution_outcome=execution_outcome,
            )
            log.info(f"  │  🔬 Dry-run: execução Docker ignorada.")
            log.info(f"  └{'─'*60}")
            return Command(
                update={
                    "result": result,
                    "attempt": attempt,
                    "current_code": current_code,
                    "final_effectiveness": attempt_effectiveness,
                    "local_history_payload": self._serialize_error_history(local_history),
                    "repo_history_payload": self._serialize_error_history(repo_history),
                    "status": "success",
                },
                goto="finish",
            )

        log.info(f"  │  🔧 Corrigindo permissões no host...")
        fix_permissions_on_host(snapshot_path)

        log.info(f"  │  🐳 Executando Docker ({len(plan.docker_commands)} cmd)...")
        docker_result = run_docker(plan.docker_commands, cwd=snapshot_path, timeout=self.docker_timeout)

        error_log = docker_result["full_log"]
        passed = tests_passed(docker_result)
        metrics = parse_cucumber_output(error_log)
        elapsed = (datetime.now() - attempt_start).seconds

        execution_metrics = collect_execution_metrics(metrics, passed)
        reproduction_metrics = {}
        if original_code:
            reproduction_metrics = collect_reproduction_metrics(
                generated_code=current_code,
                original_code=original_code,
                language=lang,
            )

        attempt_effectiveness.update(execution_metrics)
        if reproduction_metrics:
            attempt_effectiveness.update(reproduction_metrics)

        log.info(f"  │")
        log.info(f"  │  📋 OUTPUT DO CONTAINER")
        log.info(f"  │  {'─'*50}")
        for line in error_log.splitlines():
            log.info(f"  │  {line}")
        log.info(f"  │  {'─'*50}")

        analysis = ErrorAnalysis(error_log)
        if not passed and analysis.categories:
            log.info(f"  │")
            log.info(f"  │  🔎 Análise: categoria={analysis.primary_category or '?'}")
            if analysis.missing_modules:
                log.info(f"  │    Módulos inválidos: {analysis.missing_modules}")
            for hint in analysis.hints[:3]:
                log.info(f"  │    💡 {hint}")

        self._log_metrics(metrics)
        log.info(
            f"  │  rc={docker_result['returncode']} | elapsed={elapsed}s | "
            + ("✅ PASSOU" if passed else "❌ FALHOU")
        )
        log.info(f"  └{'─'*60}")

        scenarios = metrics.get("scenarios", {}) if metrics else {}
        steps = metrics.get("steps", {}) if metrics else {}
        failure_reason = None if passed else self._classify_failure_reason(analysis, metrics, docker_result)

        record = AttemptRecord(
            attempt=attempt,
            phase=phase,
            code=current_code,
            error_log=error_log,
            analysis=analysis,
            elapsed_s=elapsed,
            correction_strategy=attempt_strategy,
            failure_reason=None if passed else failure_reason,
            primary_blocker=None if passed else analysis.primary_category,
        )
        if not passed:
            local_history.add(record)
            repo_history.add(record)
            self._remember_repo_failure(
                runtime.store,
                repo,
                lang,
                snapshot.get("scenario_name"),
                record,
            )
            current_category = analysis.primary_category
            if current_category:
                if current_category == last_error_category:
                    consecutive_same_error += 1
                else:
                    consecutive_same_error = 1
                    last_error_category = current_category
            # Categoria desconhecida: preserva contador para não forçar
            # regeneração prematura quando o erro não foi classificado.
        else:
            consecutive_same_error = 0

        if not passed:
            trajectory_model = self._trajectory_model_name()
            if trajectory_model:
                error_log_path = self.trajectory_saver.save_error_log(
                    model_name=trajectory_model,
                    repository=repo,
                    scenario_name=snapshot.get("scenario_name", "unknown"),
                    attempt=attempt,
                    error_log=error_log,
                )
                if attempt_replay is None:
                    attempt_replay = self._build_replay_manifest(
                        repository=repo,
                        language=lang,
                        scenario_name=snapshot.get("scenario_name", "unknown"),
                        snapshot_path=snapshot_path,
                        target_file=plan.target_file,
                        attempt=attempt,
                        phase=phase,
                        file_extension=Path(plan.target_file).suffix,
                    )
                attempt_replay["error_log_path"] = str(error_log_path)

        execution_outcome = {
            "status": "docker_passed" if passed else "docker_failed",
            "passed": passed,
            "elapsed_s": elapsed,
            "returncode": docker_result["returncode"],
            "failure_reason": failure_reason,
            "error_category": None if passed else analysis.primary_category,
            "scenarios": scenarios,
            "steps": steps,
        }
        merged_history_for_trace = self._merge_histories(repo_history, local_history)
        attempt_replay = self._save_attempt_trajectory_snapshot(
            repo=repo,
            snapshot=snapshot,
            lang=lang,
            attempt=attempt,
            phase=phase,
            plan=plan,
            current_code=current_code,
            previous_code=previous_code,
            local_history=local_history,
            repo_history=repo_history,
            merged_history=merged_history_for_trace,
            attempt_strategy=attempt_strategy,
            attempt_agent_tools=attempt_agent_tools,
            attempt_prompt_artifacts=attempt_prompt_artifacts,
            patch_ranking=patch_ranking,
            attempt_replay=attempt_replay,
            gate_result=gate_result,
            execution_outcome=execution_outcome,
        )
        trajectory_control = self._build_attempt_control(
            attempt=attempt,
            phase=phase,
            attempt_strategy=attempt_strategy,
            plan=plan,
            previous_code=previous_code,
            current_code=current_code,
            local_history=local_history,
            repo_history=repo_history,
            merged_history=merged_history_for_trace,
            prompt_artifacts=attempt_prompt_artifacts,
            agent_tools=attempt_agent_tools,
            patch_ranking=patch_ranking,
            gate_result=gate_result,
            execution_outcome=execution_outcome,
        )

        result["attempts_log"].append({
            "attempt": attempt,
            "phase": phase,
            "correction_strategy": attempt_strategy,
            "returncode": docker_result["returncode"],
            "passed": passed,
            "elapsed_s": elapsed,
            "cucumber_metrics": metrics,
            "failure_reason": failure_reason,
            "effectiveness": attempt_effectiveness,
            "patch_ranking": patch_ranking,
            "agent_tools": attempt_agent_tools,
            "prompt_artifacts": attempt_prompt_artifacts,
            "llm_trace": self._build_llm_trace(attempt_prompt_artifacts),
            "llm_cost": summarize_prompt_artifact_costs(
                attempt_prompt_artifacts,
                include_transactions=True,
            ),
            "trajectory_control": trajectory_control,
            "replay": attempt_replay,
            "error_analysis": {
                "primary_category": analysis.primary_category,
                "missing_modules": analysis.missing_modules,
                "hints": analysis.hints[:5],
            } if not passed else None,
            "log_tail": error_log[-2000:],
        })

        if passed:
            result["success"] = True
            result["final_code"] = current_code
            result["cucumber_metrics"] = metrics
            result["effectiveness"] = attempt_effectiveness
            result["scenarios_passed"] = scenarios.get("passed", 0)
            result["scenarios_total"] = scenarios.get("total", 0)
            result["steps_passed"] = steps.get("passed", 0)
            result["steps_total"] = steps.get("total", 0)
            result["has_undefined_steps"] = (steps.get("undefined", 0) > 0) or (scenarios.get("undefined", 0) > 0)
            result["has_failed_steps"] = (steps.get("failed", 0) > 0) or (scenarios.get("failed", 0) > 0)
            result["all_steps_passed"] = (
                result["steps_total"] > 0
                and result["steps_passed"] == result["steps_total"]
                and not result["has_undefined_steps"]
                and not result["has_failed_steps"]
            )
            quality_warnings = [
                issue for issue in (gate_result.get("language") or {}).get("warning_issues", [])
                if "system-under-test fake" in issue
            ]
            if quality_warnings:
                result["quality_warnings"] = quality_warnings
                log.warning("  │  ⚠️  Possível baixa fidelidade: step definition cria substituto local do SUT")
            log.info(f"\n  ✅ {repo} passou na tentativa {attempt}/{self.max_attempts}  ({elapsed}s)")
            return Command(
                update={
                    "result": result,
                    "attempt": attempt,
                    "current_code": current_code,
                    "error_log": error_log,
                    "final_effectiveness": attempt_effectiveness,
                    "local_history_payload": self._serialize_error_history(local_history),
                    "repo_history_payload": self._serialize_error_history(repo_history),
                    "last_error_category": last_error_category,
                    "consecutive_same_error": consecutive_same_error,
                    "status": "success",
                },
                goto="finish",
            )

        result["scenarios_passed"] = scenarios.get("passed", 0)
        result["scenarios_total"] = scenarios.get("total", 0)
        result["steps_passed"] = steps.get("passed", 0)
        result["steps_total"] = steps.get("total", 0)
        result["has_undefined_steps"] = (steps.get("undefined", 0) > 0) or (scenarios.get("undefined", 0) > 0)
        result["has_failed_steps"] = (steps.get("failed", 0) > 0) or (scenarios.get("failed", 0) > 0)
        result["all_steps_passed"] = False
        if attempt < self.max_attempts:
            log.warning(f"\n  ⚠️  Falhou — preparando correção para tentativa {attempt + 1}...")
        else:
            log.error(f"\n  ❌ Todas as {self.max_attempts} tentativas esgotadas.")

        return finish_or_retry(
            current_code=current_code,
            error_log=error_log,
            last_error_category=last_error_category,
            consecutive_same_error=consecutive_same_error,
        )

    def _finalize_result_from_state(self, state: PipelineState) -> dict[str, Any]:
        snapshot = state["snapshot"]
        repo = state["repo"]
        lang = state["lang"]
        snapshot_path = state["snapshot_path"]
        result = state["result"]

        result["finished_at"] = datetime.now().isoformat()
        result["workflow_thread_id"] = state.get("thread_id")
        if not result["success"]:
            result["error"] = result.get("error") or "Máximo de tentativas atingido sem sucesso."
            if result["attempts_log"]:
                result["effectiveness"] = result["attempts_log"][-1].get("effectiveness")

        if self.use_diffs and (self.diff_stats["diff_attempts"] > 0 or self.diff_stats["diff_skipped"] > 0):
            selected_json_diff_attempts = [
                attempt for attempt in result["attempts_log"]
                if attempt.get("correction_strategy") == "json_diff"
            ]
            selected_json_diff_gate_passes = [
                attempt for attempt in selected_json_diff_attempts
                if not attempt.get("skipped_docker")
            ]
            selected_json_diff_test_passes = [
                attempt for attempt in selected_json_diff_attempts
                if attempt.get("passed") is True
            ]
            result["diff_stats"] = self.diff_stats.copy()
            result["diff_stats"].update(
                {
                    "selected_attempts": len(selected_json_diff_attempts),
                    "selected_gate_passes": len(selected_json_diff_gate_passes),
                    "selected_test_passes": len(selected_json_diff_test_passes),
                }
            )
            log.info(f"\n  📊 Estatísticas de Diffs:")
            log.info(f"    Tentativas de geração: {self.diff_stats['diff_attempts']}")
            log.info(f"    Patches válidos/aplicados: {self.diff_stats['diff_successes']}")
            log.info(f"    Falhas de geração/aplicação: {self.diff_stats['diff_failures']}")
            log.info(f"    Pulados: {self.diff_stats['diff_skipped']}")
            log.info(f"    Fallbacks para regeneração: {self.diff_stats['fallback_to_full']}")
            if self.diff_stats["diff_attempts"] > 0:
                success_rate = (self.diff_stats["diff_successes"] / self.diff_stats["diff_attempts"]) * 100
                log.info(f"    Taxa de patch válido: {success_rate:.1f}%")
            log.info(f"    Selecionado pelo reranker: {len(selected_json_diff_attempts)}")
            if selected_json_diff_attempts:
                gate_rate = (len(selected_json_diff_gate_passes) / len(selected_json_diff_attempts)) * 100
                test_rate = (len(selected_json_diff_test_passes) / len(selected_json_diff_attempts)) * 100
                log.info(f"    Aprovado no gate local: {gate_rate:.1f}%")
                log.info(f"    Passou Docker/testes: {test_rate:.1f}%")

        result["strategy_stats"] = self.strategy_stats.copy()
        patch_attempts = (
            self.strategy_stats["search_replace"]["attempts"]
            + self.strategy_stats["json_diff"]["attempts"]
        )
        patch_applied = (
            self.strategy_stats["search_replace"]["applied"]
            + self.strategy_stats["json_diff"]["applied"]
        )
        patch_no_ops = (
            self.strategy_stats["search_replace"]["no_op"]
            + self.strategy_stats["json_diff"]["no_op"]
        )
        docker_trials = [a for a in result["attempts_log"] if "returncode" in a]
        docker_passed = [a for a in docker_trials if a.get("passed")]
        syntax_trials = [a for a in result["attempts_log"] if a.get("failure_reason") != "syntax"]
        pre_execution_passed = [a for a in result["attempts_log"] if not a.get("skipped_docker")]
        result["patch_metrics"] = {
            "patch_apply_rate": (patch_applied / patch_attempts) if patch_attempts else 0.0,
            "no_op_rate": (patch_no_ops / patch_attempts) if patch_attempts else 0.0,
            "syntax_pass_rate": (len(syntax_trials) / len(result["attempts_log"])) if result["attempts_log"] else 0.0,
            "pre_execution_pass_rate": (len(pre_execution_passed) / len(result["attempts_log"])) if result["attempts_log"] else 0.0,
            "docker_pass_rate": (len(docker_passed) / len(docker_trials)) if docker_trials else 0.0,
        }
        result["patch_metrics"].update(summarize_patch_attempts(result["attempts_log"]))

        if result["patch_metrics"]["reranked_attempts"] > 0:
            log.info(f"\n  📍 Estatísticas de Reranking:")
            log.info(f"    Tentativas reranqueadas: {result['patch_metrics']['reranked_attempts']}")
            log.info(
                "    Cobertura total do candidato selecionado: "
                f"{result['patch_metrics']['selected_full_coverage_rate'] * 100:.1f}%"
            )
            log.info(
                "    Aprovado no gate local: "
                f"{result['patch_metrics']['selected_gate_pass_rate'] * 100:.1f}%"
            )
            log.info(
                "    Passou Docker/testes após seleção: "
                f"{result['patch_metrics']['selected_execution_pass_rate'] * 100:.1f}%"
            )
            if result["patch_metrics"]["line_hint_attempts"] > 0:
                log.info(
                    "    Acerto exato de linha: "
                    f"{result['patch_metrics']['selected_exact_line_hit_rate'] * 100:.1f}%"
                )
                log.info(
                    "    Acerto em raio de 10 linhas: "
                    f"{result['patch_metrics']['selected_radius_10_line_hit_rate'] * 100:.1f}%"
                )

        result["llm_cost"] = summarize_pipeline_cost(result)
        total_cost = result["llm_cost"]["total"]
        if total_cost.get("transactions"):
            log.info(
                "\n  💸 Custo OpenRouter/LLM da trajetória: "
                f"{format_cost_usd(total_cost.get('cost_usd'))} "
                f"({total_cost.get('transactions_with_cost', 0)}/"
                f"{total_cost.get('transactions', 0)} transações com custo, "
                f"tokens={total_cost.get('total_tokens', 0)})"
            )

        result["replay"] = self._build_replay_manifest(
            repository=repo,
            language=lang,
            scenario_name=snapshot.get("scenario_name", "unknown"),
            snapshot_path=snapshot_path,
            target_file=result.get("target_file"),
        )
        result["replay"]["attempts_recorded"] = len(result["attempts_log"])
        result["trace"] = self._build_result_trace(result)

        trajectory_model = self._trajectory_model_name()
        if trajectory_model:
            metadata_path = self.trajectory_saver.save_final_result(
                model_name=trajectory_model,
                repository=repo,
                scenario_name=snapshot.get("scenario_name", "unknown"),
                result=result,
            )
            result["replay"]["metadata_path"] = str(metadata_path)

        # Cobertura de system codes no código gerado
        sc_coverage = _compute_system_code_coverage(
            final_code=result.get("final_code") or "",
            system_code_files=snapshot.get("system_code_files") or [],
            language=lang,
        )
        result.update(sc_coverage)

        return result

    # ── helpers ──────────────────────────────────────────────────────────

    def _trajectory_model_name(self) -> Optional[str]:
        if not self.current_model_name:
            return None
        return f"{self.current_model_name}_{self.current_rag_mode}"

    @staticmethod
    def _reset_agent_tool_runtime(agent: Any) -> None:
        clear_fn = getattr(agent, "clear_tool_runtime_events", None)
        if callable(clear_fn):
            clear_fn()
        clear_prompts_fn = getattr(agent, "clear_prompt_artifacts", None)
        if callable(clear_prompts_fn):
            clear_prompts_fn()

    @staticmethod
    def _consume_agent_tool_trace(role: str, agent: Any) -> dict[str, Any]:
        summary_fn = getattr(agent, "consume_tool_runtime_summary", None)
        if callable(summary_fn):
            tool_runtime = summary_fn()
        else:
            get_fn = getattr(agent, "get_tool_runtime_summary", None)
            tool_runtime = get_fn() if callable(get_fn) else {
                "total_calls": 0,
                "successful_calls": 0,
                "failed_calls": 0,
                "avg_latency_ms": 0,
                "unique_tools": [],
                "tools_by_name": {},
                "events": [],
            }
            clear_fn = getattr(agent, "clear_tool_runtime_events", None)
            if callable(clear_fn):
                clear_fn()
        memory_summary_fn = getattr(agent, "get_memory_summary", None)
        memory_summary = memory_summary_fn() if callable(memory_summary_fn) else {"enabled": False}
        context_reset_summary_fn = getattr(agent, "consume_context_reset_summary", None)
        if callable(context_reset_summary_fn):
            context_resets = context_reset_summary_fn()
        else:
            context_resets = {"reset_count": 0, "events": []}
        return {
            "role": role,
            "agent_name": agent.__class__.__name__,
            "tool_runtime": tool_runtime,
            "memory_summary": memory_summary,
            "context_resets": context_resets,
        }

    @staticmethod
    def _consume_agent_prompt_artifacts(role: str, agent: Any) -> list[dict[str, Any]]:
        consume_fn = getattr(agent, "consume_prompt_artifacts", None)
        if not callable(consume_fn):
            return []

        artifacts = consume_fn() or []
        normalized: list[dict[str, Any]] = []
        for artifact in artifacts:
            if not isinstance(artifact, dict):
                continue
            normalized.append(
                {
                    "role": role,
                    "agent_name": agent.__class__.__name__,
                    **artifact,
                }
            )
        return normalized

    def _build_replay_manifest(
        self,
        *,
        repository: str,
        language: str,
        scenario_name: str | None,
        snapshot_path: str,
        target_file: str | None,
        attempt: int | None = None,
        phase: str | None = None,
        file_extension: str | None = None,
    ) -> dict[str, Any]:
        manifest = {
            "run_id": self.current_run_id,
            "model_name": self.current_model_name,
            "provider": self.current_provider,
            "rag_mode": self.current_rag_mode,
            "correction_mode": self.correction_mode,
            "repository": repository,
            "language": language,
            "scenario_name": scenario_name,
            "snapshot_path": snapshot_path,
            "target_file": target_file,
        }

        trajectory_model = self._trajectory_model_name()
        if trajectory_model:
            manifest["trajectory_model"] = trajectory_model
            manifest.update(
                self.trajectory_saver.build_replay_manifest(
                    model_name=trajectory_model,
                    repository=repository,
                    scenario_name=scenario_name or "unknown",
                    attempt=attempt,
                    phase=phase,
                    file_extension=file_extension,
                )
            )
        return manifest

    @staticmethod
    def _should_try_diffs_for_category(category: str) -> bool:
        """Decide se o modo diff é apropriado para a categoria de erro."""
        cat = (category or "").strip().lower()
        if cat in {
            "docker_daemon_error",
            "timeout_error",
            "infra_timeout",
            "connection_refused",
            "port_in_use",
        }:
            return False
        return True

    def _extract_original_code(self, snapshot: dict) -> Optional[str]:
        """
        Extrai código original dos step definitions para comparação.
        
        Retorna None se não disponível.
        """
        step_definitions_files = snapshot.get("step_definitions_files", [])
        
        if not step_definitions_files:
            snapshot_step_def = snapshot.get("snapshot_step_definition_file")
            if snapshot_step_def:
                step_definitions_files = [snapshot_step_def]

        if not step_definitions_files:
            # Tenta formato legado
            step_def_file = snapshot.get("step_definitions_file")
            if step_def_file:
                step_definitions_files = [step_def_file]
        
        if not step_definitions_files:
            return None
        
        # Concatena todos os arquivos
        original_code = "\n".join(
            sf.get("content", "") for sf in step_definitions_files
            if isinstance(sf, dict) and sf.get("content")
        )
        
        return original_code.strip() if original_code.strip() else None

    def _merge_histories(self, repo_history: ErrorHistory, local_history: ErrorHistory) -> ErrorHistory:
        """Cria um ErrorHistory mesclado de repo + local para contexto máximo."""
        merged = ErrorHistory()
        seen_keys: set[tuple[Any, ...]] = set()
        for rec in repo_history.records:
            record_key = self._attempt_record_key(rec)
            if record_key in seen_keys:
                continue
            seen_keys.add(record_key)
            merged.add(rec)
        for rec in local_history.records:
            record_key = self._attempt_record_key(rec)
            if record_key in seen_keys:
                continue
            seen_keys.add(record_key)
            merged.add(rec)
        return merged

    @staticmethod
    def _attempt_record_key(record: AttemptRecord) -> tuple[Any, ...]:
        """Chave estável para deduplicar tentativas serializadas/deserializadas."""
        return (
            record.attempt,
            record.phase,
            record.correction_strategy or "",
            record.failure_reason or "",
            record.primary_blocker or "",
            record.elapsed_s,
            record.timestamp or "",
            record.code.strip(),
            record.error_log.strip(),
        )

    def _log_metrics(self, metrics: dict) -> None:
        if not metrics["scenarios"]:
            log.info(f"  │  ⚠️  Sem métricas Cucumber no output.")
            return
        sc = metrics["scenarios"]
        st = metrics["steps"]
        passed_sc  = sc.get("passed", 0)
        failed_sc  = sc.get("failed", 0)
        total_sc   = sc.get("total", passed_sc + failed_sc)
        undef_sc   = sc.get("undefined", 0)
        passed_st  = st.get("passed", 0)
        skipped_st = st.get("skipped", 0)
        failed_st  = st.get("failed", 0)
        undef_st   = st.get("undefined", 0)
        total_st   = st.get("total", 0)
        icon_sc    = "✅" if failed_sc == 0 and undef_sc == 0 else "❌"
        log.info(f"  │")
        log.info(
            f"  │  {icon_sc} Scenarios : {passed_sc}/{total_sc} passed"
            + (f"  {failed_sc} failed" if failed_sc else "")
            + (f"  {undef_sc} undefined" if undef_sc else "")
        )
        log.info(
            f"  │  📋 Steps     : {passed_st}/{total_st} passed"
            + (f"  {failed_st} failed" if failed_st else "")
            + (f"  {skipped_st} skipped" if skipped_st else "")
            + (f"  {undef_st} undefined" if undef_st else "")
        )
        if metrics["duration"]:
            log.info(
                f"  │  ⏱️  Duração   : {metrics['duration']}"
                + (f" (steps: {metrics['executing_steps_duration']})"
                   if metrics["executing_steps_duration"] else "")
            )

    @staticmethod
    def _log_pre_execution_gate(gate_result: dict) -> None:
        auto_fixes = gate_result.get("auto_fixes_applied", [])
        if auto_fixes:
            log.info(f"  │  🔧 Correções automáticas aplicadas:")
            for correction in auto_fixes[:3]:
                log.info(f"  │     • {correction}")

        for stage in gate_result.get("stages", []):
            icon = "✓" if stage.get("passed") else "✗"
            blocking = " [bloqueante]" if stage.get("blocking") else ""
            log.info(f"  │  {icon} {stage.get('name')}: {stage.get('summary')}{blocking}")

        if gate_result.get("blocking_reasons"):
            log.warning(
                f"  │  ⚠️  {len(gate_result['blocking_reasons'])} bloqueio(s) detectado(s) no gate pré-execução:"
            )
            for reason in gate_result["blocking_reasons"][:3]:
                log.warning(f"  │     [{reason['stage']}] {reason['message']}")
                for issue in reason.get("issues", [])[:2]:
                    log.warning(f"  │       - {issue}")
                for missing_step in reason.get("missing_steps", [])[:2]:
                    log.warning(f"  │       - missing: {missing_step}")
        else:
            non_blocking_alerts = [
                stage for stage in gate_result.get("stages", [])
                if not stage.get("passed") and not stage.get("blocking")
            ]
            if non_blocking_alerts:
                log.warning("  │  ⚠️  Gate pré-execução sem bloqueios, mas com alertas locais")
            else:
                log.info(f"  │  ✓ Gate pré-execução: OK")

    @staticmethod
    def _build_pre_execution_error_log(gate_result: dict) -> str:
        lines = [
            "=== FALHA NO GATE PRÉ-EXECUÇÃO ===",
            "",
            "Resumo das etapas:",
        ]
        for stage in gate_result.get("stages", []):
            status = "PASS" if stage.get("passed") else "FAIL"
            lines.append(f"- [{status}] {stage.get('name')}: {stage.get('summary')}")

        lines.append("")
        lines.append("Bloqueios:")
        for reason in gate_result.get("blocking_reasons", []):
            lines.append(f"- [{reason['stage']}] {reason['message']}")
            for issue in reason.get("issues", []):
                lines.append(f"  - {issue}")
            for missing_step in reason.get("missing_steps", []):
                lines.append(f"  - missing_step: {missing_step}")
            patterns = reason.get("patterns", [])
            if patterns:
                lines.append(f"  - patterns_extraidos: {patterns[:10]}")

        lines.append("")
        lines.append("⚠️ Docker não será executado até o código passar no gate local.")
        return "\n".join(lines)

    @staticmethod
    def _classify_pre_execution_failure_reason(primary_blocker: str | None) -> str:
        if primary_blocker == "syntax":
            return "syntax"
        if primary_blocker == "language":
            return "pre_execution_language"
        if primary_blocker == "step_coverage":
            return "pre_execution_step_coverage"
        if primary_blocker == "compilation":
            return "pre_execution_compilation"
        if primary_blocker == "lint":
            return "pre_execution_lint"
        if primary_blocker == "focused_tests":
            return "pre_execution_focused_tests"
        return "pre_execution_unknown"

    @staticmethod
    def _classify_failure_reason(analysis: ErrorAnalysis, metrics: dict, docker_result: dict | None = None) -> str:
        """Classifica motivo principal de falha para análise posterior."""
        category = (analysis.primary_category or "").lower()
        if docker_result and docker_result.get("returncode") == -1:
            return "infra_timeout"
        if not category:
            return "unknown"
        raw_log = (analysis.raw or "").lower()
        if "features/support/" in raw_log or "features\\support\\" in raw_log:
            return "external_support_error"
        if "timeout" in category or "docker_daemon" in category or "connection_refused" in category:
            return "infra_timeout"
        if "syntax" in category:
            return "syntax"
        if "rubocop" in category:
            return "rubocop_lint"
        if "pending" in category or "undefined" in category:
            return "pending_step"
        if "missing_module" in category or "package" in category or "gem" in category:
            return "missing_module"
        if category.startswith("java_missing_symbol"):
            return "java_missing_symbol"
        if category.startswith("java_"):
            return "java_compile_or_api"
        if category == "qavajs_data_table":
            return "qavajs_data_table"
        if "type" in category or "reference" in category or "not_defined" in category:
            return "runtime"
        if "assertion" in category or "expectation" in category or "test_failed" in category:
            return "assertion"

        steps = (metrics or {}).get("steps", {})
        if steps.get("undefined", 0) > 0:
            return "pending_step"
        if steps.get("failed", 0) > 0:
            return "failed_step"
        return category

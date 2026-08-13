"""
Pipeline — Orquestrador dos três agentes.

Fluxo por snapshot:
  1. PlanningAgent   → analisa snapshot, produz ExecutionPlan
  2. UnifiedStepsAgent → gera código a partir do plano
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
import json
from pathlib import Path
import re
from typing import Any, Literal, Optional, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.agents import agent_telemetry as telem
from src.agents.correction_agent import CorrectionAgent
from src.agents.planning_agent import ExecutionPlan, PlanningAgent
from src.agents.unified_steps_agent import UnifiedStepsAgent
from src.core.project_analyzer import ProjectKnowledge
from src.core.docker_runner import run_docker
from src.core.error_analysis import AttemptRecord, ErrorAnalysis, ErrorHistory
from src.core.patch_reranker import (
    PatchCandidate,
    rank_generation_candidates,
    rank_patch_candidates,
    summarize_patch_attempts,
)
from src.core.pre_execution_gate import run_pre_execution_gate
from src.core.language_router import LanguageRouter
from src.core.syntax_validator import mask_strings_and_comments
from src.core.step_coverage import (
    compute_step_coverage,
    step_pattern_matches,
    strip_step_attachment,
)
from src.core.llm_costs import (
    format_cost_usd,
    summarize_pipeline_cost,
    summarize_prompt_artifact_costs,
)
from src.core.permissions import fix_permissions_on_host
from src.core.project_info import ProjectInfo
from src.core.trajectory_saver import TrajectorySaver  # NOVO
from src.core.tool_trace import attach_tool_trace, build_stage_tool_trace, build_tool_trace
from src.core.effectiveness import (
    collect_execution_metrics,
    collect_reproduction_metrics,
    init_effectiveness,
)
from src.core.best_attempt import (
    attempt_has_observable_execution,
    attempt_quality_key,
    attempt_selection_key,
    cucumber_metrics_from_attempt,
    cucumber_metric_counts,
    has_cucumber_metrics,
    read_attempt_code,
    select_best_attempt,
)
from src.rag.domain_inference import infer_domain_from_feature  # NOVO: Phase 2
from src.utils.code_extractor import contains_generation_artifacts, sanitize_code_artifacts
from src.utils.cucumber_parser import (
    cucumber_metrics_passed,
    parse_cucumber_output,
    tests_passed,
)
from src.utils.logger import log


# Guarda de regressão: quando ligada, o pipeline nunca deixa uma tentativa que
# regrediu (menos cenários verdes na execução real do Cucumber) substituir a
# melhor tentativa — nem como base da próxima correção, nem como resultado
# final. Preserva os steps que já passavam. Toggle único para desativar.
_REGRESSION_GUARD = True


class PipelineState(TypedDict, total=False):
    """Estado compartilhado entre os nós do workflow LangGraph do pipeline.

    Nós do grafo:
      plan → attempt → execute → (attempt | execute | finish)

    Referência: Agentless (Xia et al., 2024) — separação explícita entre
    fase de geração/correção (attempt_node) e fase de validação/execução
    (execute_node) como nós LangGraph distintos, com routing condicional.
    """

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

    # ── Novos campos (refactoring LangGraph) ─────────────────────────────
    # Staging area: telemetria da tentativa atual passada do attempt_node
    # ao execute_node (agent_tools, prompt_artifacts, patch_ranking, etc.)
    current_attempt_data: dict[str, Any]
    # Localização de falha: mapeamento determinístico erro → implementações
    # específicas que falharam (Fault Localization — AutoCodeRover, 2024)
    fault_analysis: Optional[dict[str, Any]]

    # ── Guarda de regressão / melhor-tentativa (best-so-far) ─────────────
    # Rastreiam a tentativa com mais cenários verdes na execução real, para
    # nunca perder progresso (não mexer no que já passou).
    best_code: Optional[str]
    best_scenarios_passed: int
    best_scenarios_total: int
    best_steps_passed: int
    best_steps_total: int
    best_error_log: Optional[str]
    best_fault_analysis: Optional[dict[str, Any]]
    best_attempt: int
    best_effectiveness: Optional[dict[str, Any]]
    best_cucumber_metrics: Optional[dict[str, Any]]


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


def _normalize_step_match_text(text: str) -> str:
    stripped = strip_step_attachment(text or "")
    stripped = re.sub(r"^(given|when|then|and|but)\s+", "", stripped, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", stripped).strip().lower()


def _step_texts_match(left: str, right: str) -> bool:
    left_norm = _normalize_step_match_text(left)
    right_norm = _normalize_step_match_text(right)
    if (
        step_pattern_matches(right, left)
        or step_pattern_matches(left, right)
        or step_pattern_matches(right_norm, left_norm)
        or step_pattern_matches(left_norm, right_norm)
    ):
        return True
    return bool(
        left_norm
        and right_norm
        and (
            left_norm == right_norm
            or left_norm in right_norm
            or right_norm in left_norm
        )
    )


def _ruby_step_region_end(lines: list[str], start_idx: int) -> int:
    """Return the inclusive end line for a Ruby Cucumber step block."""
    try:
        masked = mask_strings_and_comments("\n".join(lines[start_idx:]), "ruby").splitlines()
    except Exception:
        masked = lines[start_idx:]

    depth = 0
    control_openers = re.compile(
        r"^\s*(?:if|unless|while|until|case|class|module|def|begin|for)\b"
    )
    assignment_openers = re.compile(r"=\s*(?:if|unless|case|begin)\b")
    for rel_idx, masked_line in enumerate(masked):
        code_part = masked_line.split("#", 1)[0]
        depth += len(re.findall(r"\bdo\b", code_part))
        if control_openers.search(code_part) or assignment_openers.search(code_part):
            depth += 1
        depth -= len(re.findall(r"\bend\b", code_part))
        if depth <= 0 and rel_idx > 0:
            return start_idx + rel_idx
    return min(len(lines) - 1, start_idx + 17)


def _extract_cucumber_failed_steps(error_log: str) -> list[str]:
    """Extract the real failed Cucumber step(s), ignoring downstream skipped steps."""
    if not error_log:
        return []

    stack_re = re.compile(r"\.rb:\d+:in\s+[`']\"(?P<step>[^\"]+)\"['`]")
    found: list[str] = []
    for match in stack_re.finditer(error_log):
        step = match.group("step").strip()
        if step and step not in found:
            found.append(step)
    if found:
        return found[:3]

    if _extract_cucumber_failed_hooks(error_log):
        return []

    step_line_re = re.compile(
        r"^\s*(?P<keyword>Given|When|Then|And|But)\s+(?P<text>.+?)\s+#\s+.+$",
        re.IGNORECASE,
    )
    failure_markers = (
        "error)",
        "error:",
        "exception)",
        "exception:",
        "stale element reference",
        "element is not attached",
        "invalid argument",
        "invalidargumenterror",
        "expectationnotmeterror",
        "nomethoderror",
        "nameerror",
        "undefined method",
        "failed",
    )
    last_step: Optional[str] = None
    for raw_line in error_log.splitlines():
        line = re.sub(r"^[^\|]+\|\s*", "", raw_line).rstrip()
        step_match = step_line_re.match(line)
        if step_match:
            last_step = f"{step_match.group('keyword')} {step_match.group('text').strip()}"
            continue
        if not last_step:
            continue
        lowered = line.lower()
        if any(marker in lowered for marker in failure_markers):
            return [last_step]
    return []


def _extract_cucumber_failed_hooks(error_log: str) -> list[dict[str, Any]]:
    """Extract failing Cucumber hooks so they do not get blamed on skipped steps."""
    if not error_log:
        return []

    hook_refs: list[dict[str, Any]] = []
    stack_re = re.compile(
        r"(?P<path>(?:\.\/)?[^\s:]+\.rb):(?P<line>\d+):in\s+[`'](?P<context>[^`']+)['`]",
        re.IGNORECASE,
    )
    for match in stack_re.finditer(error_log):
        context = match.group("context")
        hook_match = re.search(r"\b(Before|After|Around)\b", context, re.IGNORECASE)
        if not hook_match:
            continue
        hook = hook_match.group(1).capitalize()
        hook_refs.append({
            "label": f"{hook} hook",
            "hook": hook,
            "path": match.group("path"),
            "line": int(match.group("line")),
        })

    if hook_refs:
        return hook_refs[:3]

    hook_line_re = re.compile(
        r"^\s*(?P<hook>Before|After|Around)(?:\s+hook)?(?:\s+#\s+(?P<path>[^:]+\.rb):(?P<line>\d+))?",
        re.IGNORECASE,
    )
    failure_markers = (
        "error)",
        "error:",
        "exception)",
        "exception:",
        "stale element reference",
        "element is not attached",
        "invalid argument",
        "invalidargumenterror",
        "expectationnotmeterror",
        "nomethoderror",
        "nameerror",
        "undefined method",
        "failed",
    )
    last_hook: Optional[dict[str, Any]] = None
    for raw_line in error_log.splitlines():
        line = re.sub(r"^[^\|]+\|\s*", "", raw_line).rstrip()
        hook_match = hook_line_re.match(line)
        if hook_match:
            hook = hook_match.group("hook").capitalize()
            line_no = hook_match.group("line")
            last_hook = {
                "label": f"{hook} hook",
                "hook": hook,
                "path": hook_match.group("path") or "",
                "line": int(line_no) if line_no else None,
            }
            continue
        if not last_hook:
            continue
        lowered = line.lower()
        if any(marker in lowered for marker in failure_markers):
            return [last_hook]
        if re.match(r"^\s*(Given|When|Then|And|But)\s+", line, re.IGNORECASE):
            last_hook = None
    return []


def _extract_hook_snippet(
    code: str,
    hook: str,
    language: str,
    line_number: Optional[int] = None,
) -> str:
    """Extract a Cucumber hook implementation from the generated file."""
    if not code or not hook:
        return ""
    hook_name = hook.split()[0]
    lang_norm = (language or "").lower()
    try:
        if lang_norm == "ruby":
            lines = code.splitlines()
            hook_re = re.compile(rf"^\s*{re.escape(hook_name)}\b.*\bdo\b", re.IGNORECASE)
            candidates: list[int] = []
            if line_number and 1 <= line_number <= len(lines):
                idx = line_number - 1
                candidates.extend(range(idx, max(-1, idx - 30), -1))
            candidates.extend(range(len(lines)))
            seen: set[int] = set()
            for idx in candidates:
                if idx in seen or not (0 <= idx < len(lines)):
                    continue
                seen.add(idx)
                if not hook_re.search(lines[idx]):
                    continue
                end = _ruby_step_region_end(lines, idx)
                return "\n".join(lines[idx:end + 1])[:700]
        elif lang_norm in ("typescript", "javascript", "nodejs"):
            hook_re = re.compile(
                rf"\b{re.escape(hook_name)}\s*\(.*?\{{(?P<body>.{{1,700}}?)\}}\s*\)",
                re.DOTALL | re.IGNORECASE,
            )
            match = hook_re.search(code)
            if match:
                return match.group(0)[:700]
    except Exception:
        pass
    return ""


def _extract_step_snippet(code: str, step: str, language: str) -> str:
    """Extrai o corpo da implementação de um step do código fonte (sem LLM)."""
    if not code or not step:
        return ""
    try:
        if language in ("typescript", "javascript", "nodejs"):
            pat = re.compile(
                r"""(?P<block>(?:Given|When|Then|And|But|defineStep)\s*\(\s*(?P<quote>['"`])(?P<pattern>(?:\\.|(?!(?P=quote)).)*)(?P=quote)[\s\S]{0,1200}?\n\s*\}\s*\)\s*;?)""",
                re.DOTALL | re.IGNORECASE,
            )
            for match in pat.finditer(code):
                pattern = match.group("pattern")
                if step_pattern_matches(step, pattern):
                    return match.group("block")[:700]
            return ""
        elif language == "ruby":
            lines = code.splitlines()
            step_re = re.compile(
                r"""^\s*(?:Given|When|Then|And|But)\s*(?:\(\s*)?(?P<quote>['"])(?P<pattern>(?:\\.|(?!(?P=quote)).)*)(?P=quote)""",
                re.IGNORECASE,
            )
            regex_re = re.compile(
                r"""^\s*(?:Given|When|Then|And|But)\s*(?:\(\s*)?/\^?(?P<pattern>.+?)\$?/""",
                re.IGNORECASE,
            )
            for idx, line in enumerate(lines):
                match = step_re.search(line) or regex_re.search(line)
                if not match:
                    continue
                pattern = match.group("pattern")
                if not step_pattern_matches(step, pattern):
                    continue
                end = _ruby_step_region_end(lines, idx)
                return "\n".join(lines[idx:end + 1])[:700]
            return ""
        elif language == "java":
            lines = code.splitlines()
            annotation_re = re.compile(
                r'^\s*@(?P<kw>Given|When|Then|And|But)\s*\(\s*"(?P<pattern>(?:\\.|[^"])*)',
                re.IGNORECASE,
            )
            for idx, line in enumerate(lines):
                match = annotation_re.search(line)
                if not match or not step_pattern_matches(step, match.group("pattern")):
                    continue
                end = min(len(lines) - 1, idx + 25)
                depth = 0
                seen_method_body = False
                for scan_idx in range(idx + 1, len(lines)):
                    code_part = lines[scan_idx].split("//", 1)[0]
                    depth += code_part.count("{")
                    if "{" in code_part:
                        seen_method_body = True
                    depth -= code_part.count("}")
                    if seen_method_body and depth <= 0:
                        end = scan_idx
                        break
                return "\n".join(lines[idx:end + 1])[:700]
            return ""
        else:
            return ""
    except Exception:
        pass
    return ""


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
        generation_agent:  UnifiedStepsAgent,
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
        generation_samples: int = 1,
    ):
        self.planning_agent   = planning_agent
        self.generation_agent = generation_agent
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
        # Best-of-N na geração: nº de amostras (MESMO modelo) selecionadas pelo
        # gate. 1 = comportamento atual (single-shot). >1 = test-time compute.
        self.generation_samples = max(1, int(generation_samples or 1))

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
        """
        Grafo LangGraph com 5 nós explícitos.

        Topologia:
          START → plan → attempt → execute
          execute → [pass]        → finish → END
          execute → [infra_error] → execute   (retry Docker sem mutar código)
          execute → [code_error]  → attempt   (correção com fault_analysis)
          attempt → [max_reached] → finish

        Literatura:
          - Agentless (Xia et al., 2024): separação plan/generate/validate
          - SWE-agent (Yang et al., 2024): retry loop como arestas de grafo
        """
        workflow = StateGraph(PipelineState)
        workflow.add_node("plan",    self._graph_plan_node)
        workflow.add_node("attempt", self._graph_attempt_node)
        workflow.add_node("execute", self._graph_execute_node)
        workflow.add_node("finish",  self._graph_finish_node)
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
            "nodes": ["plan", "attempt", "execute", "finish"],
            "routing": {
                "plan":    ["attempt"],
                "attempt": ["execute", "finish"],
                "execute": ["attempt", "execute", "finish"],
                "finish":  ["END"],
            },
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
            # best-so-far (guarda de regressão) — sentinela -1 até 1ª execução real
            "best_code": None,
            "best_scenarios_passed": -1,
            "best_scenarios_total": 0,
            "best_steps_passed": -1,
            "best_steps_total": 0,
            "best_error_log": None,
            "best_fault_analysis": None,
            "best_attempt": 0,
            "best_effectiveness": None,
            "best_cucumber_metrics": None,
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
        tool_trace = result.get("tool_trace")
        if not isinstance(tool_trace, dict):
            tool_trace = build_tool_trace(result)
        attempt_tool_traces = list(tool_trace.get("attempts") or [])
        attempts_trace: list[dict[str, Any]] = []
        for index, attempt in enumerate(result.get("attempts_log") or []):
            if not isinstance(attempt, dict):
                continue
            llm_trace = attempt.get("llm_trace")
            if not isinstance(llm_trace, list):
                llm_trace = cls._build_llm_trace(attempt.get("prompt_artifacts") or [])
            attempt_tool_trace = attempt.get("tool_trace")
            if not isinstance(attempt_tool_trace, dict) and index < len(attempt_tool_traces):
                attempt_tool_trace = attempt_tool_traces[index]
            attempts_trace.append(
                {
                    "attempt": attempt.get("attempt"),
                    "phase": attempt.get("phase"),
                    "correction_strategy": attempt.get("correction_strategy"),
                    "passed": attempt.get("passed"),
                    "failure_reason": attempt.get("failure_reason"),
                    "error": attempt.get("error"),
                    "replay": attempt.get("replay"),
                    "rag_debug": attempt.get("rag_debug"),
                    "llm_cost": attempt.get("llm_cost")
                    or summarize_prompt_artifact_costs(
                        attempt.get("prompt_artifacts") or [],
                        include_transactions=True,
                    ),
                    "llm_trace": llm_trace,
                    "tool_trace": attempt_tool_trace or build_stage_tool_trace(
                        attempt.get("agent_tools") or [],
                        stage="attempt",
                        attempt=int(attempt.get("attempt", 0) or 0),
                        phase=str(attempt.get("phase") or ""),
                        correction_strategy=str(attempt.get("correction_strategy") or ""),
                        passed=attempt.get("passed") if isinstance(attempt.get("passed"), bool) else None,
                        failure_reason=attempt.get("failure_reason"),
                    ),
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
                "tool_trace": tool_trace.get("planning"),
                "llm_cost": planning_stage.get("llm_cost")
                or summarize_prompt_artifact_costs(
                    planning_prompt_artifacts,
                    include_transactions=True,
                ),
            },
            "trajectory": attempts_trace,
            "tool_trace": tool_trace,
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
            "tool_trace": build_stage_tool_trace(
                agent_tools,
                stage="attempt",
                attempt=attempt,
                phase=phase,
                correction_strategy=attempt_strategy,
                passed=(
                    execution_outcome.get("passed")
                    if isinstance(execution_outcome, dict)
                    and isinstance(execution_outcome.get("passed"), bool)
                    else None
                ),
                failure_reason=(
                    execution_outcome.get("failure_reason")
                    if isinstance(execution_outcome, dict)
                    and execution_outcome.get("failure_reason")
                    else None
                ),
            ),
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
        rag_debug: Optional[dict[str, Any]] = None,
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
                    "rag_debug": rag_debug,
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
    ) -> Command[Literal["attempt", "finish"]]:
        snapshot = state["snapshot"]
        repo = state["repo"]
        result = state["result"]

        # Isola a memória de cada agente pelo identificador único do snapshot,
        # impedindo que contexto do snapshot N-1 vaze para o snapshot N via InMemorySaver.
        _tid = f"{repo}-{(snapshot or {}).get('scenario_name', 'default')}"
        if hasattr(self.planning_agent, "set_thread_id"):
            self.planning_agent.set_thread_id(f"{_tid}-planning")
        if hasattr(self.generation_agent, "set_thread_id"):
            self.generation_agent.set_thread_id(f"{_tid}-steps")
        if hasattr(self.correction_agent, "set_thread_id"):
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
                "current_attempt_data": {},
                "fault_analysis": None,
                "status": "planned",
            },
            goto="attempt",
        )

    # ── Novos nós LangGraph ──────────────────────────────────────────────

    def _graph_attempt_node(
        self,
        state: PipelineState,
        runtime: Runtime[Any],
    ) -> Command[Literal["execute", "finish"]]:
        """
        Nó de tentativa: geração (attempt==1 / force_regen) OU correção (attempt>1).

        Correção: todas as estratégias habilitadas são executadas e seus candidatos
        coletados; o reranker seleciona o melhor — sem 'break' após primeiro sucesso.
        Literatura: Agentless §3.3 (Xia et al., 2024) — N patches independentes → rerank.

        Recebe `fault_analysis` do execute_node para focalizar a correção nas
        implementações que efetivamente falharam.
        Literatura: AutoCodeRover §4.1 (Zhang et al., 2024) — fault localization
        antes de patch generation.
        """
        snapshot          = state["snapshot"]
        repo              = state["repo"]
        lang              = state["lang"]
        snapshot_path     = state["snapshot_path"]
        result            = state["result"]
        plan              = self._deserialize_plan(state["plan_payload"])
        feature_domain    = state["feature_domain"]
        # Injeta o contexto de navegação de repo (guard de contaminação): a
        # repo_navigation_tool só enxerga o snapshot e NUNCA o arquivo-alvo
        # (ground truth) nem step definitions. Fonte de verdade = pipeline.
        try:
            from src.agents.project_tools import set_active_repo_context
            set_active_repo_context(
                repo_root=snapshot_path, target_file=plan.target_file, language=lang
            )
        except Exception:
            pass
        local_history     = self._deserialize_error_history(state.get("local_history_payload"))
        repo_history      = self._deserialize_error_history(state.get("repo_history_payload"))
        current_code      = state.get("current_code")
        error_log         = state.get("error_log")
        last_error_category   = state.get("last_error_category")
        consecutive_same_error = int(state.get("consecutive_same_error", 0) or 0)
        fault_analysis    = state.get("fault_analysis")   # from execute_node

        attempt = int(state.get("attempt", 0) or 0) + 1
        if attempt > self.max_attempts:
            return Command(update={"status": "exhausted"}, goto="finish")

        force_regen = (attempt > 1 and consecutive_same_error >= 2)
        if force_regen:
            log.warning(f"\n  ⚠️  Ciclo detectado — mesmo erro por {consecutive_same_error} tentativas. Forçando regeneração.")
            consecutive_same_error = 0

        phase            = "geração" if (attempt == 1 or force_regen) else "correção"
        attempt_strategy = "generation" if (attempt == 1 or force_regen) else "full_regeneration"
        patch_ranking: Optional[list[dict[str, Any]]] = None
        attempt_agent_tools:    list[dict[str, Any]] = []
        attempt_prompt_artifacts: list[dict[str, Any]] = []
        attempt_start = datetime.now()
        previous_code = current_code or ""
        rag_debug_payload: Optional[dict[str, Any]] = None

        log.info(f"\n  ┌─ Tentativa {attempt}/{self.max_attempts} [{phase}] {'─'*40}")
        result["attempts"] = attempt

        try:
            if attempt == 1 or force_regen:
                # ── GERAÇÃO ───────────────────────────────────────────────
                merged_history = self._merge_histories(repo_history, local_history)
                rag_context = None
                if self.use_rag and self._rag_manager:
                    try:
                        if force_regen and error_log:
                            rag_debug_payload = self._rag_manager.get_context_debug_for_correction(
                                error_log=error_log,
                                current_code=current_code or "",
                                language=plan.language,
                                top_k=3,
                            )
                            rag_context = rag_debug_payload.get("agent_context") or ""
                            if rag_context:
                                log.info(f"    📚 RAG (regen): {len(rag_context)} chars")
                        else:
                            rag_debug_payload = self._rag_manager.get_context_debug_for_step_generation(
                                feature_content=plan.feature_content,
                                steps_to_implement=plan.steps_to_implement,
                                language=plan.language,
                                top_k=3,
                                domain=feature_domain,
                            )
                            rag_context = rag_debug_payload.get("agent_context") or ""
                            # (A) União: além do dataset externo, injeta o contexto
                            # semântico do PRÓPRIO repo-alvo (fonte autoritativa). O guard
                            # de contaminação já está ativo (set_active_repo_context acima):
                            # o arquivo-alvo nunca é indexado.
                            try:
                                from src.agents.project_tools import build_repo_semantic_block
                                repo_block = build_repo_semantic_block(
                                    query=plan.feature_content, top_k=4
                                )
                                if repo_block:
                                    rag_context = (
                                        f"{repo_block}\n\n{rag_context}" if rag_context else repo_block
                                    )
                                    if rag_debug_payload is not None:
                                        extra_contexts = rag_debug_payload.setdefault("additional_contexts", [])
                                        extra_contexts.append({
                                            "source": "target_repo_semantic_block",
                                            "query": plan.feature_content,
                                            "context": repo_block,
                                            "context_chars": len(repo_block),
                                        })
                            except Exception as e:
                                log.warning(f"    ⚠️  bloco semântico do repo-alvo falhou: {e}")
                            if rag_debug_payload is not None:
                                rag_debug_payload = self._finalize_rag_debug_payload(
                                    rag_debug_payload,
                                    attempt=attempt,
                                    phase=phase,
                                    correction_strategy=attempt_strategy,
                                    agent_name="UnifiedStepsAgent",
                                    agent_context=rag_context or "",
                                )
                            if rag_context:
                                log.info(f"    📚 RAG: {len(rag_context)} chars (domain={feature_domain})")
                    except Exception as e:
                        log.warning(f"    ⚠️  RAG falhou: {e}")

                attempt_strategy = "generation" if attempt == 1 else "full_regeneration"
                if rag_debug_payload is not None:
                    rag_debug_payload = self._finalize_rag_debug_payload(
                        rag_debug_payload,
                        attempt=attempt,
                        phase=phase,
                        correction_strategy=attempt_strategy,
                        agent_name="UnifiedStepsAgent",
                        agent_context=rag_context or "",
                    )
                if self.use_specialized_agents:
                    generation_agent = self.language_router.route(
                        plan,
                        self.llm,
                        timeout_seconds=self.llm_timeout,
                    )
                    generation_agent.set_thread_id(
                        f"{repo}-{(snapshot or {}).get('scenario_name', 'default')}-steps"
                    )
                    log.info(f"    🎯 Usando agente de geração: {generation_agent.__class__.__name__}")
                else:
                    generation_agent = self.generation_agent
                    log.info(f"    🎯 Usando agente de geração configurado: {generation_agent.__class__.__name__}")

                if self.generation_samples <= 1:
                    self._reset_agent_tool_runtime(generation_agent)
                    try:
                        current_code = generation_agent.generate(plan, rag_context=rag_context)
                    finally:
                        attempt_agent_tools.append(
                            self._consume_agent_tool_trace(role="generation", agent=generation_agent)
                        )
                        attempt_prompt_artifacts.extend(
                            self._consume_agent_prompt_artifacts(role="generation", agent=generation_agent)
                        )
                else:
                    # ── Best-of-N: amostra N gerações (MESMO modelo) e seleciona a
                    # melhor pelos sinais de qualidade do gate (sem Docker extra).
                    # Cada amostra usa thread_id próprio → memória limpa/independente.
                    # Lit: Agentless §3.3 (Xia et al., 2024) / S* (2025).
                    _n = self.generation_samples
                    _sc = (snapshot or {}).get("scenario_name", "default")
                    log.info(f"    🎲 Best-of-N: gerando {_n} candidato(s) (seleção por gate)...")
                    gen_candidates: list[PatchCandidate] = []
                    for _s in range(_n):
                        if hasattr(generation_agent, "set_thread_id"):
                            generation_agent.set_thread_id(f"{repo}-{_sc}-steps-s{_s + 1}")
                        self._reset_agent_tool_runtime(generation_agent)
                        code_s = ""
                        try:
                            code_s = generation_agent.generate(plan, rag_context=rag_context)
                        except Exception as _gen_err:
                            log.warning(f"      ⚠️  Amostra {_s + 1}/{_n} falhou: {_gen_err}")
                        finally:
                            attempt_agent_tools.append(
                                self._consume_agent_tool_trace(
                                    role=f"generation_sample_{_s + 1}", agent=generation_agent
                                )
                            )
                            attempt_prompt_artifacts.extend(
                                self._consume_agent_prompt_artifacts(
                                    role=f"generation_sample_{_s + 1}", agent=generation_agent
                                )
                            )
                        if code_s and code_s.strip():
                            gen_candidates.append(
                                PatchCandidate(
                                    strategy="generation",
                                    code=code_s,
                                    metadata={"sample": _s + 1},
                                )
                            )

                    # Restaura o thread_id canônico (o loop usou -sN por amostra),
                    # para não vazar o thread da última amostra para etapas seguintes.
                    if hasattr(generation_agent, "set_thread_id"):
                        generation_agent.set_thread_id(f"{repo}-{_sc}-steps")

                    if len(gen_candidates) > 1:
                        # host_project_checks=False: o ranking best-of-N NÃO deve
                        # escrever candidatos sobre o target_file (ground truth) em
                        # disco — usa só os sinais estáticos baratos do gate. O
                        # vencedor ainda passa pelo gate COMPLETO no execute_node.
                        gen_ranked = rank_generation_candidates(
                            candidates=gen_candidates,
                            language=lang,
                            expected_steps=plan.steps_to_implement,
                            file_extension=plan.file_extension,
                            snapshot_path=snapshot_path,
                            target_file=plan.target_file,
                            scenario_name=plan.scenario_name,
                            enable_host_project_checks=False,
                        )
                        selected_gen  = gen_ranked[0]
                        current_code  = selected_gen.code
                        patch_ranking = [c.to_dict() for c in gen_ranked[:3]]
                        log.info(
                            f"    🏁 Best-of-N: sample "
                            f"{selected_gen.metadata.get('sample', '?')}/{_n} escolhido "
                            f"(score={selected_gen.total_score:.2f}, "
                            f"{len(gen_ranked)} avaliado(s))"
                        )
                        for _alt in gen_ranked[1:3]:
                            log.info(
                                f"       ↳ sample {_alt.metadata.get('sample', '?')} "
                                f"score={_alt.total_score:.2f}"
                            )
                    elif gen_candidates:
                        current_code = gen_candidates[0].code
                        log.info("    🎲 Best-of-N: apenas 1 candidato válido — usando-o.")
                    else:
                        current_code = ""
                        log.warning("    ⚠️  Best-of-N: nenhum candidato válido gerado.")
            else:
                # ── CORREÇÃO ──────────────────────────────────────────────
                merged_history = self._merge_histories(repo_history, local_history)
                rag_context = None
                if self.use_rag and self._rag_manager and error_log:
                    try:
                        rag_debug_payload = self._rag_manager.get_context_debug_for_correction(
                            error_log=error_log,
                            current_code=current_code or "",
                            language=plan.language,
                            top_k=2,
                        )
                        rag_context = rag_debug_payload.get("agent_context") or ""
                        rag_debug_payload = self._finalize_rag_debug_payload(
                            rag_debug_payload,
                            attempt=attempt,
                            phase=phase,
                            correction_strategy=attempt_strategy,
                            agent_name="CorrectionAgent",
                            agent_context=rag_context or "",
                        )
                        if rag_context:
                            log.info(f"    📚 RAG: {len(rag_context)} chars de exemplos de correção")
                    except Exception as e:
                        log.warning(f"    ⚠️  RAG correção falhou: {e}")

                error_category = (ErrorAnalysis(error_log or "").primary_category or "").lower()
                infra_only_categories = {
                    "docker_daemon_error", "timeout_error",
                    "connection_refused", "port_in_use",
                }

                correction_applied = False
                if error_category in infra_only_categories:
                    log.info(
                        f"  ↪️  Erro de infraestrutura '{error_category}': "
                        "reexecutando sem mutar código."
                    )
                    attempt_strategy  = "retry_execution"
                    correction_applied = True
                    strategies: list[str] = []
                else:
                    self._reset_agent_tool_runtime(self.correction_agent)

                correction_agent_invoked = False
                try:
                    if not correction_applied:
                        should_try_diffs = self._should_try_diffs_for_category(error_category)
                        capabilities = getattr(self.llm, "_brin_capabilities", None)
                        supports_json_mode = (
                            bool(getattr(capabilities, "supports_json_mode", False))
                            if capabilities is not None else True
                        )
                        prefer_search_replace = not supports_json_mode
                        pending_like_category = error_category in {
                            "pending_step", "undefined_step",
                            "undefined_steps", "undefined_steps_alt",
                        }

                        force_full_regeneration = False
                        if self.use_diffs and should_try_diffs:
                            if not (previous_code or "").strip():
                                log.info(
                                    "  ↪️  Código atual vazio/inexistente: "
                                    "pulando diff incremental e regenerando arquivo completo."
                                )
                                self.diff_stats["diff_skipped"] += 1
                                self.diff_stats["fallback_to_full"] += 1
                                force_full_regeneration = True
                            elif error_category == "truncated_code":
                                log.info(
                                    "  ↪️  Código truncado detectado: "
                                    "pulando diff incremental e regenerando arquivo completo."
                                )
                                self.diff_stats["diff_skipped"] += 1
                                self.diff_stats["fallback_to_full"] += 1
                                force_full_regeneration = True

                            if force_full_regeneration:
                                strategies = ["full_regeneration"]
                            elif pending_like_category:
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
                                log.info(
                                    f"  ↪️  Pulando patch incremental para categoria "
                                    f"'{error_category or 'desconhecida'}' (usando regeneração completa)"
                                )
                                self.diff_stats["diff_skipped"] += 1
                                self.diff_stats["fallback_to_full"] += 1
                            strategies = ["full_regeneration"]

                        patch_candidates: list[PatchCandidate] = []
                        strategy_errors: list[str] = []

                        # Memória de erro (comunicação entre agentes via pipeline/LangGraph):
                        # informa ao CorrectionAgent COMO o gerador produziu este código —
                        # além do código + log que ele já recebe. Pode ser enriquecido depois
                        # com a trajetória de tool calls do gerador (generation artifacts).
                        _gen_strategy = (getattr(plan, "strategy", "") or "").strip()
                        _best_sc  = int(state.get("best_scenarios_passed", -1) or -1)
                        _best_tot = int(state.get("best_scenarios_total", 0) or 0)
                        _best_st  = int(state.get("best_steps_passed", -1) or -1)
                        _best_st_total = int(state.get("best_steps_total", 0) or 0)
                        _preserve_note = (
                            f"So far the best attempt made {_best_sc}/{_best_tot} scenario(s) "
                            f"and {_best_st}/{_best_st_total} step(s) pass. "
                            "PRESERVE the step definitions that already work — change ONLY what the "
                            "failing steps require. Do NOT rewrite, rename, or alter passing step definitions."
                            if (_REGRESSION_GUARD and (_best_sc > 0 or _best_st > 0)) else ""
                        )
                        _repair_instruction = (
                            "The failing file is incomplete/truncated. Regenerate one complete, syntactically valid file."
                            if error_category == "truncated_code"
                            else "Fix its actual mistakes; do not regenerate from scratch."
                        )
                        generation_context = "\n".join(filter(None, [
                            f"Strategy the generator followed: {_gen_strategy}" if _gen_strategy else "",
                            f"The failing file above is the generator's output (failed {merged_history.attempt_count} time(s) so far).",
                            _repair_instruction,
                            _preserve_note,
                        ])) or None

                        for strategy in strategies:
                            try:
                                if strategy == "search_replace":
                                    self.strategy_stats["search_replace"]["attempts"] += 1
                                    log.info("  🎯 Tentando correção SEARCH/REPLACE (CAT+EDIT)...")
                                    correction_agent_invoked = True
                                    edits = self.correction_agent.analyze_and_search_replace(
                                        plan=plan,
                                        current_code=previous_code,
                                        error_log=error_log or "",
                                        error_history=merged_history,
                                        rag_context=rag_context,
                                        fault_analysis=fault_analysis,
                                        generation_context=generation_context,
                                    )
                                    patched_code, summary = self.generation_agent.apply_correction(
                                        plan=plan,
                                        current_code=previous_code,
                                        search_replace_edits=edits,
                                        strict=False,
                                        return_summary=True,
                                    )
                                    if not summary.get("code_changed"):
                                        self.strategy_stats["search_replace"]["no_op"] += 1
                                        raise ValueError("SEARCH/REPLACE applied with no real change (no-op)")
                                    self.strategy_stats["search_replace"]["applied"] += 1
                                    patch_candidates.append(
                                        PatchCandidate(
                                            strategy="search_replace",
                                            code=patched_code,
                                            metadata={"summary": summary, "edits_count": len(edits)},
                                        )
                                    )
                                    # Sem break: coleta todos os candidatos para o reranker
                                    # Lit: Agentless §3.3 — multi-patch sampling + selection

                                elif strategy == "json_diff":
                                    self.strategy_stats["json_diff"]["attempts"] += 1
                                    self.diff_stats["diff_attempts"] += 1
                                    log.info("  🎯 Tentando correção com JSON diffs...")
                                    correction_agent_invoked = True
                                    diffs = self.correction_agent.analyze_and_diff(
                                        plan=plan,
                                        current_code=previous_code,
                                        error_log=error_log or "",
                                        error_history=merged_history,
                                        rag_context=rag_context,
                                        fault_analysis=fault_analysis,
                                        generation_context=generation_context,
                                    )
                                    patched_code, summary = self.generation_agent.apply_correction(
                                        plan=plan,
                                        current_code=previous_code,
                                        diffs=diffs,
                                        strict=False,
                                        return_summary=True,
                                    )
                                    if not summary.get("code_changed"):
                                        self.strategy_stats["json_diff"]["no_op"] += 1
                                        self.diff_stats["diff_no_op"] += 1
                                        raise ValueError("JSON diff applied with no real change (no-op)")
                                    self.strategy_stats["json_diff"]["applied"] += 1
                                    self.diff_stats["diff_successes"] += 1
                                    patch_candidates.append(
                                        PatchCandidate(
                                            strategy="json_diff",
                                            code=patched_code,
                                            metadata={"summary": summary, "diffs_count": len(diffs)},
                                        )
                                    )
                                    # Sem break: coleta todos os candidatos

                                else:  # full_regeneration
                                    self.strategy_stats["full_regeneration"]["attempts"] += 1
                                    correction_agent_invoked = True
                                    regenerated_code = self.correction_agent.correct(
                                        plan=plan,
                                        current_code=previous_code,
                                        error_log=error_log or "",
                                        error_history=merged_history,
                                        rag_context=rag_context,
                                        fault_analysis=fault_analysis,
                                        generation_context=generation_context,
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

                            except Exception as strategy_error:
                                strategy_errors.append(f"{strategy}: {strategy_error}")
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
                            ranked = rank_patch_candidates(
                                base_code=previous_code,
                                candidates=[
                                    PatchCandidate(
                                        strategy=c.strategy,
                                        code=c.code,
                                        metadata={
                                            **c.metadata,
                                            "forbidden_modules": merged_history.all_missing_modules,
                                        },
                                    )
                                    for c in patch_candidates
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
                            selected = ranked[0]
                            current_code    = selected.code
                            attempt_strategy = selected.strategy
                            self.strategy_stats[attempt_strategy]["selected"] += 1
                            patch_ranking   = [c.to_dict() for c in ranked[:3]]
                            correction_applied = True
                            log.info(
                                f"  🏁 Melhor candidato: {attempt_strategy} "
                                f"(score={selected.total_score:.2f}, "
                                f"similarity={selected.similarity:.3f}, "
                                f"{len(ranked)} candidato(s) avaliado(s))"
                            )
                            for alt in ranked[1:3]:
                                log.info(f"     ↳ alternativa {alt.strategy} score={alt.total_score:.2f}")

                        if not correction_applied:
                            detail = "; ".join(strategy_errors[-3:])
                            if detail:
                                raise ValueError(
                                    "No correction strategy could generate a valid patch. "
                                    f"Last errors: {detail}"
                                )
                            raise ValueError("No correction strategy could generate a valid patch")
                finally:
                    correction_tools = self._consume_agent_tool_trace(
                        role="correction",
                        agent=self.correction_agent,
                    )
                    correction_runtime = correction_tools.get("tool_runtime") or {}
                    if correction_agent_invoked or int(correction_runtime.get("total_calls", 0) or 0) > 0:
                        attempt_agent_tools.append(correction_tools)

        except Exception as e:
            elapsed = (datetime.now() - attempt_start).seconds
            failure_error_log = "\n".join(
                part for part in [error_log or "", str(e)] if str(part or "").strip()
            )
            log.error(f"  │  ❌ Agente falhou ({elapsed}s): {e}")
            result["attempts_log"].append({
                "attempt": attempt,
                "phase": phase,
                "error": str(e),
                "elapsed_s": elapsed,
                "correction_strategy": attempt_strategy,
                "failure_reason": "agent_error",
                "patch_ranking": patch_ranking,
                "rag_debug": rag_debug_payload,
                "agent_tools": attempt_agent_tools,
                "prompt_artifacts": attempt_prompt_artifacts,
                "llm_trace": self._build_llm_trace(attempt_prompt_artifacts),
                "llm_cost": summarize_prompt_artifact_costs(
                    attempt_prompt_artifacts, include_transactions=True
                ),
            })
            log.info(f"  └{'─'*60}")
            goto: Literal["attempt", "finish"] = (
                "attempt" if attempt < self.max_attempts else "finish"
            )
            return Command(
                update={
                    "result": result,
                    "attempt": attempt,
                    "current_code": current_code or previous_code,
                    "error_log": failure_error_log,
                    "last_error_category": last_error_category,
                    "consecutive_same_error": consecutive_same_error,
                    "local_history_payload": self._serialize_error_history(local_history),
                    "repo_history_payload":  self._serialize_error_history(repo_history),
                    "status": "agent_error",
                },
                goto=goto,
            )

        # ── Empacota telemetria para execute_node ─────────────────────────
        if rag_debug_payload is not None:
            rag_debug_payload = self._finalize_rag_debug_payload(
                rag_debug_payload,
                attempt=attempt,
                phase=phase,
                correction_strategy=attempt_strategy,
                agent_name=(
                    "CorrectionAgent"
                    if "corre" in phase.lower()
                    else "UnifiedStepsAgent"
                ),
                agent_context=rag_context or "",
            )

        current_attempt_data: dict[str, Any] = {
            "attempt":            attempt,
            "phase":              phase,
            "start_time":         attempt_start.isoformat(),
            "correction_strategy": attempt_strategy,
            "agent_tools":        attempt_agent_tools,
            "prompt_artifacts":   attempt_prompt_artifacts,
            "patch_ranking":      patch_ranking,
            "previous_code":      previous_code,
            "rag_debug":          rag_debug_payload,
        }

        return Command(
            update={
                "result": result,
                "attempt": attempt,
                "current_code": current_code,
                "consecutive_same_error": consecutive_same_error,
                "last_error_category": last_error_category,
                "current_attempt_data": current_attempt_data,
                "local_history_payload": self._serialize_error_history(local_history),
                "repo_history_payload":  self._serialize_error_history(repo_history),
                "status": "attempting",
            },
            goto="execute",
        )

    def _graph_execute_node(
        self,
        state: PipelineState,
        runtime: Runtime[Any],
    ) -> Command[Literal["attempt", "execute", "finish"]]:
        """
        Nó de execução: self-eval semântico → gate pré-execução → Docker.

        Routing:
          - self-eval falhou (attempt==1) → attempt (retry com fault_analysis)
          - gate bloqueou                 → attempt
          - Docker passou                 → finish
          - erro de infra                 → execute  (retry Docker)
          - erro de código                → attempt  (correction com fault_analysis)

        Self-eval (attempt==1):
          Literatura: Constitutional AI (Bai et al., 2022) — auto-avaliação
          semântica barata antes de execução custosa.

        Fault localization:
          Literatura: AutoCodeRover §4.1 (Zhang et al., 2024) — mapear erro
          para implementação específica antes de gerar patch.
        """
        snapshot      = state["snapshot"]
        repo          = state["repo"]
        lang          = state["lang"]
        snapshot_path = state["snapshot_path"]
        result        = state["result"]
        plan          = self._deserialize_plan(state["plan_payload"])
        local_history = self._deserialize_error_history(state.get("local_history_payload"))
        repo_history  = self._deserialize_error_history(state.get("repo_history_payload"))
        current_code  = state.get("current_code") or ""
        error_log     = state.get("error_log")
        last_error_category    = state.get("last_error_category")
        consecutive_same_error = int(state.get("consecutive_same_error", 0) or 0)
        original_code = state.get("original_code")
        attempt       = int(state.get("attempt", 0) or 0)

        # Recupera telemetria acumulada pelo attempt_node
        cad = dict(state.get("current_attempt_data") or {})
        attempt_start_str    = cad.get("start_time")
        attempt_start        = (datetime.fromisoformat(attempt_start_str)
                                if attempt_start_str else datetime.now())
        phase                = cad.get("phase", "execução")
        attempt_strategy     = cad.get("correction_strategy", "unknown")
        attempt_agent_tools  = list(cad.get("agent_tools") or [])
        attempt_prompt_artifacts = list(cad.get("prompt_artifacts") or [])
        patch_ranking        = cad.get("patch_ranking")
        previous_code        = cad.get("previous_code") or current_code
        rag_debug_payload    = cad.get("rag_debug")
        attempt_replay: Optional[dict[str, Any]] = None
        gate_result: Optional[dict[str, Any]]    = None

        def _retry_or_finish(
            new_error_log: str,
            failure_reason: str,
            analysis: Optional["ErrorAnalysis"] = None,
        ) -> Command:
            """Actualiza contadores e roteia para attempt ou finish."""
            nonlocal consecutive_same_error, last_error_category
            if analysis is None:
                analysis = ErrorAnalysis(new_error_log)
            cat = analysis.primary_category
            if cat:
                if cat == last_error_category:
                    consecutive_same_error += 1
                else:
                    consecutive_same_error = 1
                    last_error_category = cat
            fl = self._localize_fault(current_code, new_error_log, lang, plan)
            # Guarda de regressão também no caminho gate-blocked/self-eval: se já
            # existe uma melhor tentativa com verde, a próxima correção parte dela
            # (esta tentativa não executou nada verde), não do código bloqueado.
            base_code, base_err, base_fault = current_code, new_error_log, fl
            if _REGRESSION_GUARD:
                _bsc = int(state.get("best_scenarios_passed", -1) or -1)
                _bst = int(state.get("best_steps_passed", -1) or -1)
                _bcode = state.get("best_code")
                _best_metrics = state.get("best_cucumber_metrics")
                if _bcode and (
                    _bsc > 0
                    or _bst > 0
                    or has_cucumber_metrics(_best_metrics)
                ):
                    base_code = _bcode
                    base_err = state.get("best_error_log") or new_error_log
                    base_fault = state.get("best_fault_analysis")
            goto: Literal["attempt", "finish"] = (
                "attempt" if attempt < self.max_attempts else "finish"
            )
            return Command(
                update={
                    "result": result,
                    "attempt": attempt,
                    "current_code": base_code,
                    "error_log": base_err,
                    "last_error_category": last_error_category,
                    "consecutive_same_error": consecutive_same_error,
                    "local_history_payload": self._serialize_error_history(local_history),
                    "repo_history_payload":  self._serialize_error_history(repo_history),
                    "fault_analysis": base_fault,
                    "status": "retry" if goto == "attempt" else "exhausted",
                },
                goto=goto,
            )

        # ── Sanitização e escrita em disco ───────────────────────────────
        try:
            current_code = sanitize_code_artifacts(current_code or "")
            if not current_code.strip():
                raise ValueError("Agent output is empty after sanitization")
            if contains_generation_artifacts(current_code):
                raise ValueError("Agent output contains invalid markers/fences")
            Path(plan.target_file).parent.mkdir(parents=True, exist_ok=True)
            Path(plan.target_file).write_text(current_code, encoding="utf-8")
            log.info(f"  │  💾 Arquivo salvo: {plan.target_file}")
            attempt_replay = self._build_replay_manifest(
                repository=repo, language=lang,
                scenario_name=snapshot.get("scenario_name", "unknown"),
                snapshot_path=snapshot_path, target_file=plan.target_file,
                attempt=attempt, phase=phase,
                file_extension=Path(plan.target_file).suffix,
            )
        except Exception as e:
            log.error(f"  │  ❌ Erro ao salvar: {e}")
            result["attempts_log"].append({
                "attempt": attempt, "phase": phase, "error": str(e),
                "correction_strategy": attempt_strategy,
                "failure_reason": "write_error",
                "replay": attempt_replay,
                "rag_debug": rag_debug_payload,
                "agent_tools": attempt_agent_tools,
                "prompt_artifacts": attempt_prompt_artifacts,
                "llm_trace": self._build_llm_trace(attempt_prompt_artifacts),
                "llm_cost": summarize_prompt_artifact_costs(
                    attempt_prompt_artifacts, include_transactions=True
                ),
            })
            log.info(f"  └{'─'*60}")
            goto = "attempt" if attempt < self.max_attempts else "finish"
            return Command(
                update={
                    "result": result, "attempt": attempt, "current_code": current_code,
                    "local_history_payload": self._serialize_error_history(local_history),
                    "repo_history_payload":  self._serialize_error_history(repo_history),
                    "status": "write_error",
                },
                goto=goto,
            )

        # ── Self-eval semântico (apenas na 1ª geração) ───────────────────
        if attempt == 1 and current_code.strip():
            self_eval = self._self_evaluate_code(
                code=current_code, plan=plan, language=lang
            )
            self_eval_artifact = self_eval.pop("_prompt_artifact", None)
            if isinstance(self_eval_artifact, dict):
                attempt_prompt_artifacts.append({
                    "role": "self_eval",
                    "agent_name": "PipelineSelfEval",
                    **self_eval_artifact,
                })
            if not self_eval.get("passed", True):
                issues = self_eval.get("issues", [])
                log.info(f"  │  🧠 Self-eval: falhou — {len(issues)} problema(s)")
                for issue in issues[:3]:
                    log.info(f"  │     - {issue}")
                se_error_log = (
                    "=== SELF-EVAL SEMÂNTICO FALHOU ===\n"
                    + "\n".join(f"- {i}" for i in issues)
                )
                result["attempts_log"].append({
                    "attempt": attempt, "phase": phase,
                    "correction_strategy": attempt_strategy,
                    "failure_reason": "self_eval_failed",
                    "self_eval": self_eval,
                    "rag_debug": rag_debug_payload,
                    "agent_tools": attempt_agent_tools,
                    "prompt_artifacts": attempt_prompt_artifacts,
                    "llm_trace": self._build_llm_trace(attempt_prompt_artifacts),
                    "llm_cost": summarize_prompt_artifact_costs(
                        attempt_prompt_artifacts, include_transactions=True
                    ),
                })
                log.info(f"  └{'─'*60}")
                return _retry_or_finish(se_error_log, "self_eval_failed")
            log.info(f"  │  🧠 Self-eval: OK")

        # ── Gate pré-execução ────────────────────────────────────────────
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
                "run_id": self.current_run_id, "attempt": attempt,
                "repository": repo, "scenario_name": plan.scenario_name,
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

        compilation_metrics  = gate_result["compilation"]
        attempt_effectiveness = init_effectiveness()
        attempt_effectiveness.update(compilation_metrics)

        if gate_result["should_skip_docker"]:
            gate_error_log    = self._build_pre_execution_error_log(gate_result)
            elapsed           = (datetime.now() - attempt_start).seconds
            gate_failure_reason = self._classify_pre_execution_failure_reason(gate_result["primary_blocker"])
            error_analysis    = ErrorAnalysis(gate_error_log)
            record = AttemptRecord(
                attempt=attempt, phase="validation", code=current_code,
                error_log=gate_error_log, analysis=error_analysis, elapsed_s=elapsed,
                correction_strategy=attempt_strategy, failure_reason=gate_failure_reason,
                primary_blocker=gate_result["primary_blocker"],
            )
            local_history.add(record)
            repo_history.add(record)
            self._remember_repo_failure(
                runtime.store, repo, lang, snapshot.get("scenario_name"), record
            )
            trajectory_model = self._trajectory_model_name()
            if trajectory_model:
                error_log_path = self.trajectory_saver.save_error_log(
                    model_name=trajectory_model, repository=repo,
                    scenario_name=snapshot.get("scenario_name", "unknown"),
                    attempt=attempt, error_log=gate_error_log,
                )
                if attempt_replay is None:
                    attempt_replay = self._build_replay_manifest(
                        repository=repo, language=lang,
                        scenario_name=snapshot.get("scenario_name", "unknown"),
                        snapshot_path=snapshot_path, target_file=plan.target_file,
                        attempt=attempt, phase=phase,
                        file_extension=Path(plan.target_file).suffix,
                    )
                attempt_replay["error_log_path"] = str(error_log_path)

            execution_outcome = {
                "status": "pre_execution_blocked", "elapsed_s": elapsed,
                "failure_reason": gate_failure_reason,
                "error_category": error_analysis.primary_category,
            }
            merged_h = self._merge_histories(repo_history, local_history)
            attempt_replay = self._save_attempt_trajectory_snapshot(
                repo=repo, snapshot=snapshot, lang=lang, attempt=attempt,
                phase=phase, plan=plan, current_code=current_code,
                previous_code=previous_code, local_history=local_history,
                repo_history=repo_history, merged_history=merged_h,
                attempt_strategy=attempt_strategy,
                attempt_agent_tools=attempt_agent_tools,
                attempt_prompt_artifacts=attempt_prompt_artifacts,
                patch_ranking=patch_ranking, attempt_replay=attempt_replay,
                gate_result=gate_result, execution_outcome=execution_outcome,
                rag_debug=rag_debug_payload,
            )
            trajectory_control = self._build_attempt_control(
                attempt=attempt, phase=phase,
                attempt_strategy=attempt_strategy, plan=plan,
                previous_code=previous_code, current_code=current_code,
                local_history=local_history, repo_history=repo_history,
                merged_history=merged_h,
                prompt_artifacts=attempt_prompt_artifacts,
                agent_tools=attempt_agent_tools,
                patch_ranking=patch_ranking, gate_result=gate_result,
                execution_outcome=execution_outcome,
            )
            result["attempts_log"].append({
                "attempt": attempt, "phase": phase,
                "correction_strategy": attempt_strategy, "elapsed_s": elapsed,
                "auto_fixes_applied": len(gate_result["auto_fixes_applied"]),
                "skipped_docker": True,
                "error": (
                    gate_result["blocking_reasons"][0]["message"]
                    if gate_result["blocking_reasons"]
                    else "Gate pré-execução falhou"
                ),
                "failure_reason": gate_failure_reason,
                "effectiveness": attempt_effectiveness,
                "pre_execution_gate": {
                    "primary_blocker": gate_result["primary_blocker"],
                    "stages": gate_result["stages"],
                    "blocking_reasons": gate_result["blocking_reasons"],
                },
                "patch_ranking": patch_ranking,
                "rag_debug": rag_debug_payload,
                "agent_tools": attempt_agent_tools,
                "prompt_artifacts": attempt_prompt_artifacts,
                "llm_trace": self._build_llm_trace(attempt_prompt_artifacts),
                "llm_cost": summarize_prompt_artifact_costs(
                    attempt_prompt_artifacts, include_transactions=True
                ),
                "trajectory_control": trajectory_control,
                "replay": attempt_replay,
                "error_analysis": {
                    "primary_category": error_analysis.primary_category,
                    "missing_modules":  error_analysis.missing_modules,
                    "hints": error_analysis.hints[:5],
                } if error_analysis.categories else None,
                "log_tail": gate_error_log[-2000:],
            })
            log.info(f"  │  ⏭️  Pulando Docker — prosseguindo para correção...")
            log.info(f"  └{'─'*60}")
            return _retry_or_finish(gate_error_log, gate_failure_reason, error_analysis)

        # ── Dry-run ──────────────────────────────────────────────────────
        if self.dry_run:
            result["success"]         = True
            result["final_code"]      = current_code
            result["all_steps_passed"]  = False
            result["has_undefined_steps"] = False
            result["has_failed_steps"]    = False
            result["effectiveness"]   = attempt_effectiveness
            execution_outcome = {
                "status": "dry_run",
                "elapsed_s": (datetime.now() - attempt_start).seconds,
            }
            attempt_replay = self._save_attempt_trajectory_snapshot(
                repo=repo, snapshot=snapshot, lang=lang, attempt=attempt,
                phase=phase, plan=plan, current_code=current_code,
                previous_code=previous_code, local_history=local_history,
                repo_history=repo_history,
                merged_history=self._merge_histories(repo_history, local_history),
                attempt_strategy=attempt_strategy,
                attempt_agent_tools=attempt_agent_tools,
                attempt_prompt_artifacts=attempt_prompt_artifacts,
                patch_ranking=patch_ranking, attempt_replay=attempt_replay,
                gate_result=gate_result, execution_outcome=execution_outcome,
                rag_debug=rag_debug_payload,
            )
            log.info(f"  │  🔬 Dry-run: execução Docker ignorada.")
            log.info(f"  └{'─'*60}")
            return Command(
                update={
                    "result": result, "attempt": attempt,
                    "current_code": current_code,
                    "final_effectiveness": attempt_effectiveness,
                    "local_history_payload": self._serialize_error_history(local_history),
                    "repo_history_payload":  self._serialize_error_history(repo_history),
                    "status": "success",
                },
                goto="finish",
            )

        # ── Docker ───────────────────────────────────────────────────────
        log.info(f"  │  🔧 Corrigindo permissões no host...")
        fix_permissions_on_host(snapshot_path)
        docker_timeout = self._docker_timeout_for(plan)
        log.info(
            f"  │  🐳 Executando Docker ({len(plan.docker_commands)} cmd, timeout={docker_timeout}s)..."
        )
        docker_result = self._run_docker_with_infra_retry(
            plan.docker_commands, snapshot_path, docker_timeout
        )
        error_log = docker_result["full_log"]
        passed    = tests_passed(docker_result)
        metrics   = parse_cucumber_output(error_log)
        elapsed   = (datetime.now() - attempt_start).seconds

        execution_metrics = collect_execution_metrics(metrics, passed)
        reproduction_metrics: dict = {}
        # repro restrita aos steps que o .feature EXIGE (ground truth do snapshot):
        # feature_content + step_definition_matches + step_definitions_files. Isto é
        # cálculo de MÉTRICA de avaliação (não altera a lógica dos agentes) e mantém
        # o effectiveness.reproduction do result coerente com o baseline_metrics.
        # Ver src/core/effectiveness.collect_reproduction_metrics.
        step_matches = snapshot.get("step_definition_matches", [])
        step_files = snapshot.get("step_definitions_files", [])
        if original_code or step_matches:
            reproduction_metrics = collect_reproduction_metrics(
                generated_code=current_code,
                original_code=original_code or "",
                language=lang,
                feature_content=plan.feature_content,
                step_definition_matches=step_matches,
                step_definition_files=step_files,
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

        scenarios = (metrics or {}).get("scenarios", {})
        steps_m   = (metrics or {}).get("steps", {})
        failure_reason = (
            None if passed
            else self._classify_failure_reason(analysis, metrics, docker_result)
        )
        record = AttemptRecord(
            attempt=attempt, phase=phase, code=current_code, error_log=error_log,
            analysis=analysis, elapsed_s=elapsed, correction_strategy=attempt_strategy,
            failure_reason=None if passed else failure_reason,
            primary_blocker=None if passed else analysis.primary_category,
        )
        if not passed:
            local_history.add(record)
            repo_history.add(record)
            self._remember_repo_failure(
                runtime.store, repo, lang, snapshot.get("scenario_name"), record
            )
            cat = analysis.primary_category
            if cat:
                if cat == last_error_category:
                    consecutive_same_error += 1
                else:
                    consecutive_same_error = 1
                    last_error_category = cat
        else:
            consecutive_same_error = 0

        if not passed:
            trajectory_model = self._trajectory_model_name()
            if trajectory_model:
                error_log_path = self.trajectory_saver.save_error_log(
                    model_name=trajectory_model, repository=repo,
                    scenario_name=snapshot.get("scenario_name", "unknown"),
                    attempt=attempt, error_log=error_log,
                )
                if attempt_replay is None:
                    attempt_replay = self._build_replay_manifest(
                        repository=repo, language=lang,
                        scenario_name=snapshot.get("scenario_name", "unknown"),
                        snapshot_path=snapshot_path, target_file=plan.target_file,
                        attempt=attempt, phase=phase,
                        file_extension=Path(plan.target_file).suffix,
                    )
                attempt_replay["error_log_path"] = str(error_log_path)

        execution_outcome = {
            "status": "docker_passed" if passed else "docker_failed",
            "passed": passed, "elapsed_s": elapsed,
            "returncode": docker_result["returncode"],
            "failure_reason": failure_reason,
            "error_category": None if passed else analysis.primary_category,
            "scenarios": scenarios, "steps": steps_m,
        }
        merged_h2 = self._merge_histories(repo_history, local_history)
        attempt_replay = self._save_attempt_trajectory_snapshot(
            repo=repo, snapshot=snapshot, lang=lang, attempt=attempt,
            phase=phase, plan=plan, current_code=current_code,
            previous_code=previous_code, local_history=local_history,
            repo_history=repo_history, merged_history=merged_h2,
            attempt_strategy=attempt_strategy,
            attempt_agent_tools=attempt_agent_tools,
            attempt_prompt_artifacts=attempt_prompt_artifacts,
            patch_ranking=patch_ranking, attempt_replay=attempt_replay,
            gate_result=gate_result, execution_outcome=execution_outcome,
            rag_debug=rag_debug_payload,
        )
        trajectory_control = self._build_attempt_control(
            attempt=attempt, phase=phase, attempt_strategy=attempt_strategy,
            plan=plan, previous_code=previous_code, current_code=current_code,
            local_history=local_history, repo_history=repo_history,
            merged_history=merged_h2, prompt_artifacts=attempt_prompt_artifacts,
            agent_tools=attempt_agent_tools, patch_ranking=patch_ranking,
            gate_result=gate_result, execution_outcome=execution_outcome,
        )
        result["attempts_log"].append({
            "attempt": attempt, "phase": phase,
            "correction_strategy": attempt_strategy,
            "returncode": docker_result["returncode"],
            "passed": passed, "elapsed_s": elapsed,
            "cucumber_metrics": metrics, "failure_reason": failure_reason,
            "effectiveness": attempt_effectiveness,
            "patch_ranking": patch_ranking,
            "rag_debug": rag_debug_payload,
            "agent_tools": attempt_agent_tools,
            "prompt_artifacts": attempt_prompt_artifacts,
            "llm_trace": self._build_llm_trace(attempt_prompt_artifacts),
            "llm_cost": summarize_prompt_artifact_costs(
                attempt_prompt_artifacts, include_transactions=True
            ),
            "trajectory_control": trajectory_control,
            "replay": attempt_replay,
            "error_analysis": {
                "primary_category": analysis.primary_category,
                "missing_modules":  analysis.missing_modules,
                "hints": analysis.hints[:5],
            } if not passed else None,
            "log_tail": error_log[-2000:],
        })

        if passed:
            result["success"]        = True
            result["final_code"]     = current_code
            result["cucumber_metrics"] = metrics
            result["effectiveness"]  = attempt_effectiveness
            result["scenarios_passed"] = scenarios.get("passed", 0)
            result["scenarios_total"]  = scenarios.get("total", 0)
            result["steps_passed"]   = steps_m.get("passed", 0)
            result["steps_total"]    = steps_m.get("total", 0)
            result["has_undefined_steps"] = (
                (steps_m.get("undefined", 0) > 0) or (scenarios.get("undefined", 0) > 0)
            )
            result["has_failed_steps"] = (
                (steps_m.get("failed", 0) > 0) or (scenarios.get("failed", 0) > 0)
            )
            result["all_steps_passed"] = (
                result["steps_total"] > 0
                and result["steps_passed"] == result["steps_total"]
                and not result["has_undefined_steps"]
                and not result["has_failed_steps"]
            )
            quality_warnings = [
                issue for issue in
                (gate_result or {}).get("language", {}).get("warning_issues", [])
                if "system-under-test fake" in issue
            ]
            if quality_warnings:
                result["quality_warnings"] = quality_warnings
                log.warning("  │  ⚠️  Possível baixa fidelidade: step definition cria substituto local do SUT")
            log.info(f"\n  ✅ {repo} passou na tentativa {attempt}/{self.max_attempts}  ({elapsed}s)")
            return Command(
                update={
                    "result": result, "attempt": attempt,
                    "current_code": current_code, "error_log": error_log,
                    "final_effectiveness": attempt_effectiveness,
                    "local_history_payload": self._serialize_error_history(local_history),
                    "repo_history_payload":  self._serialize_error_history(repo_history),
                    "last_error_category": last_error_category,
                    "consecutive_same_error": consecutive_same_error,
                    "status": "success",
                },
                goto="finish",
            )

        result["scenarios_passed"] = scenarios.get("passed", 0)
        result["scenarios_total"]  = scenarios.get("total", 0)
        result["steps_passed"]     = steps_m.get("passed", 0)
        result["steps_total"]      = steps_m.get("total", 0)
        result["has_undefined_steps"] = (
            (steps_m.get("undefined", 0) > 0) or (scenarios.get("undefined", 0) > 0)
        )
        result["has_failed_steps"] = (
            (steps_m.get("failed", 0) > 0) or (scenarios.get("failed", 0) > 0)
        )
        result["all_steps_passed"] = False

        # Localiza falha para focalizar próxima correção
        fault_analysis = self._localize_fault(current_code, error_log, lang, plan)

        # ── Guarda de regressão / melhor-tentativa (best-so-far) ─────────
        # Cenários/steps vêm da execução real (fonte de verdade). Se esta
        # tentativa melhorou a melhor execução observável da trajetória, vira a
        # nova melhor; se uma tentativa posterior não tem métricas ou regrediu,
        # a próxima correção parte da MELHOR tentativa — nunca perde steps que
        # já passavam.
        sc_passed = int(scenarios.get("passed", 0) or 0)
        sc_total  = int(scenarios.get("total", 0) or 0)
        st_passed = int(steps_m.get("passed", 0) or 0)

        best_update: dict[str, Any] = {}
        base_code_next      = current_code
        base_error_log_next = error_log
        base_fault_next     = fault_analysis

        st_total = int(steps_m.get("total", 0) or 0)
        current_attempt_summary = {
            "attempt": attempt,
            "passed": passed,
            "returncode": docker_result["returncode"],
            "cucumber_metrics": metrics,
        }
        prev_best_metrics = state.get("best_cucumber_metrics")
        prev_best_summary = (
            {
                "attempt": state.get("best_attempt"),
                "passed": False,
                "returncode": 1,
                "cucumber_metrics": prev_best_metrics,
            }
            if has_cucumber_metrics(prev_best_metrics)
            else None
        )
        current_observable = attempt_has_observable_execution(current_attempt_summary)
        prev_observable = attempt_has_observable_execution(prev_best_summary)

        if (
            _REGRESSION_GUARD
            and current_observable
            and (
                not prev_observable
                or attempt_selection_key(current_attempt_summary)
                > attempt_selection_key(prev_best_summary)
            )
        ):
            best_update = {
                "best_code": current_code,
                "best_scenarios_passed": sc_passed,
                "best_scenarios_total": sc_total,
                "best_steps_passed": st_passed,
                "best_steps_total": st_total,
                "best_error_log": error_log,
                "best_fault_analysis": fault_analysis,
                "best_attempt": attempt,
                "best_effectiveness": attempt_effectiveness,
                "best_cucumber_metrics": metrics,
            }
        elif _REGRESSION_GUARD and prev_observable:
            # Reverte em REGRESSÃO medida ou em tentativa sem output Cucumber
            # depois de uma melhor execução real. Infra transitória continua
            # sendo tratada antes por _run_docker_with_infra_retry.
            prev_best_code = state.get("best_code")
            current_key = (
                attempt_quality_key(current_attempt_summary)
                if current_observable else (-1,)
            )
            if prev_best_code and attempt_quality_key(prev_best_summary) > current_key:
                prev_counts = cucumber_metric_counts(prev_best_metrics)
                base_code_next      = prev_best_code
                base_error_log_next = state.get("best_error_log") or error_log
                base_fault_next     = state.get("best_fault_analysis")
                log.warning(
                    f"  ⛑️  Regressão detectada: tentativa {attempt} passou "
                    f"{sc_passed}/{sc_total} cenário(s), {st_passed}/{st_total} step(s) "
                    f"vs melhor {prev_counts['scenarios_passed']}/"
                    f"{prev_counts['scenarios_total']} cenário(s), "
                    f"{prev_counts['steps_passed']}/{prev_counts['steps_total']} step(s) "
                    f"(tentativa #{state.get('best_attempt')}). "
                    f"A próxima correção parte da MELHOR tentativa — steps verdes preservados."
                )

        if attempt < self.max_attempts:
            log.warning(f"\n  ⚠️  Falhou — preparando correção para tentativa {attempt + 1}...")
        else:
            log.error(f"\n  ❌ Todas as {self.max_attempts} tentativas esgotadas.")

        goto2: Literal["attempt", "finish"] = (
            "attempt" if attempt < self.max_attempts else "finish"
        )
        _update: dict[str, Any] = {
            "result": result, "attempt": attempt,
            "current_code": base_code_next, "error_log": base_error_log_next,
            "last_error_category": last_error_category,
            "consecutive_same_error": consecutive_same_error,
            "local_history_payload": self._serialize_error_history(local_history),
            "repo_history_payload":  self._serialize_error_history(repo_history),
            "fault_analysis": base_fault_next,
            "status": "retry" if goto2 == "attempt" else "exhausted",
        }
        _update.update(best_update)
        return Command(update=_update, goto=goto2)

    def _graph_finish_node(self, state: PipelineState) -> dict[str, Any]:
        # Limpa o contexto de navegação de repo ao encerrar o snapshot.
        try:
            from src.agents.project_tools import clear_active_repo_context
            clear_active_repo_context()
        except Exception:
            pass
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
            "rag_debug": [],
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

    # ── Helpers de análise ────────────────────────────────────────────────

    def _localize_fault(
        self,
        current_code: str,
        error_log: str,
        lang: str,
        plan: Any,
    ) -> Optional[dict[str, Any]]:
        """
        Mapeia deterministicamente o error_log para as implementações de step
        específicas que causaram a falha.

        Não usa LLM — extrai padrões de erro com regex e cruza com os corpos
        de step no código atual.

        Literatura: AutoCodeRover §4.1 (Zhang et al., 2024) — fault localization
        antes de patch generation melhora precisão cirúrgica da correção.
        """
        if not error_log or not current_code:
            return None
        try:
            failing_steps: list[str] = []
            failing_hooks: list[str] = []
            step_snippets: dict[str, str] = {}
            hook_snippets: dict[str, str] = {}
            error_patterns: list[str] = []

            failed_hooks = _extract_cucumber_failed_hooks(error_log)
            focused_failed_steps = _extract_cucumber_failed_steps(error_log)
            if focused_failed_steps:
                failed_hooks = []
            for step in focused_failed_steps:
                if step not in error_patterns:
                    error_patterns.append(step)
            if failed_hooks:
                for hook_ref in failed_hooks:
                    label = str(hook_ref.get("label") or "").strip()
                    if label and label not in error_patterns:
                        error_patterns.append(label)
                    if label and label not in failing_hooks:
                        failing_hooks.append(label)
                        snippet = _extract_hook_snippet(
                            current_code,
                            label,
                            lang,
                            hook_ref.get("line"),
                        )
                        if snippet:
                            hook_snippets[label] = snippet

            # Extrai padrões de erro (mensagens de falha Cucumber)
            if not focused_failed_steps and not failed_hooks:
                for pattern in [
                    r"(?:Given|When|Then|And|But)\s+(.+?)\s*\((?:FAILED|UNDEFINED|PENDING)\)",
                    r"Undefined step: (.+?)$",
                    r"Failed:\s+(.+?)$",
                ]:
                    for m in re.finditer(pattern, error_log, re.MULTILINE | re.IGNORECASE):
                        ep = m.group(1).strip()
                        if ep and ep not in error_patterns:
                            error_patterns.append(ep)

            # Correlaciona padrões de erro com implementações no código
            steps_to_check = list(plan.steps_to_implement or []) if plan else []
            lang_norm = (lang or "").lower()
            for step in steps_to_check:
                if any(_step_texts_match(ep, step) for ep in error_patterns):
                    failing_steps.append(step)
                    # Extrai implementação do step do código atual
                    snippet = _extract_step_snippet(current_code, step, lang_norm)
                    if snippet:
                        step_snippets[step] = snippet

            if not failing_steps and error_patterns and not focused_failed_steps and not failed_hooks:
                # Fallback restrito: quando não há step falho determinístico, evita
                # arrastar todos os skipped; no máximo o primeiro padrão explícito.
                for step in steps_to_check:
                    if _step_texts_match(error_patterns[0], step):
                        failing_steps.append(step)
                        snippet = _extract_step_snippet(current_code, step, lang_norm)
                        if snippet:
                            step_snippets[step] = snippet
                        break

            if not (failing_steps or failing_hooks or error_patterns):
                return None

            return {
                "failing_steps": failing_steps,
                "failing_hooks": failing_hooks,
                "first_failed_step": (
                    failing_steps[0]
                    if failing_steps
                    else (failing_hooks[0] if failing_hooks else (error_patterns[0] if error_patterns else ""))
                ),
                "step_snippets": step_snippets,
                "hook_snippets": hook_snippets,
                "error_patterns": error_patterns[:6],
            }
        except Exception as e:
            log.debug(f"  ℹ️  _localize_fault: {e}")
            return None

    def _self_evaluate_code(
        self,
        code: str,
        plan: Any,
        language: str,
    ) -> dict[str, Any]:
        """
        Gate semântico barato via LLM estruturado antes de executar Docker.

        Usa Pydantic structured output para avaliar se o código gerado implementa
        corretamente os steps do plano, sem precisar executar o container.

        Literatura: Constitutional AI (Bai et al., 2022) — auto-avaliação antes
        de etapas custosas; self-refinement (Madaan et al., 2023) — detectar erros
        semânticos antes de feedback externo.
        """
        try:
            from pydantic import BaseModel, Field as PF
            from langchain_core.messages import HumanMessage, SystemMessage

            class _SelfEvalSchema(BaseModel):
                passed: bool = PF(description="True if the code correctly implements ALL required step patterns")
                issues: list[str] = PF(default_factory=list, description="list of semantic issues found (empty when passed=true)")
                confidence: float = PF(default=1.0, description="confidence in assessment 0.0-1.0")

            coverage = compute_step_coverage(plan.steps_to_implement or [], code or "", language)
            expected = int(coverage.get("expected_steps", 0) or 0)
            covered = int(coverage.get("covered_steps", 0) or 0)
            ambiguous = int(coverage.get("ambiguous_step_count", 0) or 0)
            if expected and (covered != expected or ambiguous):
                issues = []
                missing = coverage.get("missing_steps") or []
                if missing:
                    issues.append(f"Missing step coverage: {missing[:5]}")
                if ambiguous:
                    issues.append(f"Ambiguous step definitions: {coverage.get('ambiguous_steps', [])[:3]}")
                return {"passed": False, "issues": issues or ["Step coverage failed"], "confidence": 1.0}

            unique_steps: list[str] = []
            seen_steps: set[str] = set()
            for raw_step in plan.steps_to_implement or []:
                step = strip_step_attachment(raw_step)
                key = re.sub(r"\s+", " ", step.strip()).lower()
                if not key or key in seen_steps:
                    continue
                seen_steps.add(key)
                unique_steps.append(step)

            steps_list = "\n".join(f"  - {s}" for s in unique_steps[:20])
            code_excerpt = self._build_self_eval_code_excerpt(code or "", language)
            system_msg = (
                "You are a code reviewer. Evaluate if the provided step definitions correctly "
                "implement all required Cucumber step patterns. Be concise."
            )
            user_msg = (
                f"Language: {language}\n"
                f"Required unique step-definition patterns (DocString/DataTable metadata stripped):\n{steps_list}\n\n"
                f"Relevant code excerpt for evaluation:\n{code_excerpt}\n\n"
                "Does this code implement ALL required unique step-definition patterns? "
                "A single Cucumber step definition is sufficient for repeated scenario occurrences. "
                "Do not report missing step definitions if they are present in the excerpt. "
                "Do not report truncation unless the excerpt explicitly says it was truncated inside a step body. "
                "List only concrete semantic issues."
            )

            artifact = telem.new_prompt_artifact(
                kind="self_eval",
                system_prompt=system_msg,
                user_prompt=user_msg,
                metadata={
                    "language": language,
                    "scenario_name": getattr(plan, "scenario_name", ""),
                    "expected_steps": expected,
                    "covered_steps": covered,
                    "ambiguous_step_count": ambiguous,
                },
            )
            try:
                structured_llm = self.llm.with_structured_output(
                    _SelfEvalSchema,
                    include_raw=True,
                )
            except TypeError:
                structured_llm = self.llm.with_structured_output(_SelfEvalSchema)

            invoke_result = structured_llm.invoke([
                SystemMessage(content=system_msg),
                HumanMessage(content=user_msg),
            ])
            raw_msg = None
            parsing_error = None
            result = invoke_result
            if isinstance(invoke_result, dict):
                raw_msg = invoke_result.get("raw")
                result = invoke_result.get("parsed")
                parsing_error = invoke_result.get("parsing_error")
            usage_msg = raw_msg if raw_msg is not None else invoke_result
            usage = (
                telem.usage_from_result({"messages": [usage_msg]}, llm=self.llm)
                if usage_msg is not None
                else {}
            )
            if not isinstance(result, _SelfEvalSchema):
                response_payload = {
                    "passed": True,
                    "issues": [],
                    "confidence": 0.0,
                    "skipped": True,
                    "skip_reason": "self_eval_parse_failed",
                }
                if parsing_error is not None:
                    artifact.setdefault("metadata", {})["parsing_error"] = (
                        f"{type(parsing_error).__name__}: {str(parsing_error)[:300]}"
                    )
                if raw_msg is not None:
                    artifact.setdefault("response_metadata", {})["raw_content_preview"] = (
                        telem.content_to_str(getattr(raw_msg, "content", ""))[:500]
                    )
                telem.attach_response_text(
                    [artifact],
                    artifact.get("artifact_id"),
                    json.dumps(response_payload, ensure_ascii=False),
                    usage=usage,
                )
                return {
                    **response_payload,
                    "_prompt_artifact": artifact,
                }
            filtered_issues = self._filter_self_eval_issues_after_coverage(
                result.issues,
                coverage,
            )
            response_payload = {
                "passed": not filtered_issues,
                "issues": filtered_issues,
                "confidence": result.confidence,
                "filtered_issues": [
                    issue for issue in (result.issues or []) if issue not in filtered_issues
                ],
            }
            telem.attach_response_text(
                [artifact],
                artifact.get("artifact_id"),
                json.dumps(response_payload, ensure_ascii=False),
                usage=usage,
            )
            return {
                **response_payload,
                "_prompt_artifact": artifact,
            }
        except Exception as e:
            log.debug(f"  ℹ️  _self_evaluate_code: {e}")
            return {"passed": True, "issues": [], "skipped": True}

    @staticmethod
    def _ruby_step_region_end(lines: list[str], start_idx: int) -> int:
        return _ruby_step_region_end(lines, start_idx)

    @staticmethod
    def _build_self_eval_code_excerpt(code: str, language: str, max_chars: int = 6000) -> str:
        """Build a compact excerpt centered on step definitions for LLM self-eval."""
        if not code:
            return ""

        lines = code.splitlines()
        selected_indexes: set[int] = set()

        for idx, line in enumerate(lines):
            stripped = line.strip()
            if (
                stripped.startswith("import ")
                or stripped.startswith("const ")
                or stripped.startswith("require ")
                or stripped.startswith("package ")
            ):
                if idx < 40:
                    selected_indexes.add(idx)

        if (language or "").lower() in ("typescript", "javascript", "nodejs"):
            step_re = re.compile(
                r"\b(?:Given|When|Then|And|But|Before|After|Around|defineStep)\s*\("
            )
        elif (language or "").lower() == "ruby":
            step_re = re.compile(r"^\s*(?:Given|When|Then|And|But|Before|After|Around)\b")
        elif (language or "").lower() == "java":
            step_re = re.compile(r"^\s*@(?:Given|When|Then|And|But|Before|After|BeforeAll|AfterAll)\s*\(")
        else:
            step_re = re.compile(r"\b(?:Given|When|Then|And|But|Before|After|Around|defineStep)\b")

        for idx, line in enumerate(lines):
            if not step_re.search(line):
                continue
            if (language or "").lower() == "ruby":
                start = max(0, idx - 1)
                end = min(len(lines), Pipeline._ruby_step_region_end(lines, idx) + 1)
            else:
                start = max(0, idx - 1)
                end = min(len(lines), idx + 18)
            selected_indexes.update(range(start, end))

        if not selected_indexes:
            excerpt = "\n".join(lines[: min(len(lines), 120)])
        else:
            ordered = sorted(selected_indexes)
            excerpt_lines: list[str] = []
            previous = None
            for idx in ordered:
                if previous is not None and idx > previous + 1:
                    excerpt_lines.append("...")
                excerpt_lines.append(lines[idx])
                previous = idx
            excerpt = "\n".join(excerpt_lines)

        if len(excerpt) <= max_chars:
            return excerpt
        return excerpt[:max_chars] + "\n... [self-eval excerpt truncated after complete selected regions]"

    @staticmethod
    def _filter_self_eval_issues_after_coverage(
        issues: list[str],
        coverage: dict[str, Any],
    ) -> list[str]:
        """Drop LLM self-eval issues contradicted by deterministic coverage.

        Cucumber step definitions are intentionally reusable: `{int}`, `{string}`,
        regex captures, and one DocString pattern may cover many concrete scenario
        occurrences. If deterministic coverage already proved all expected steps
        match, self-eval must not block on "missing step definition" prose.
        """
        expected = int(coverage.get("expected_steps", 0) or 0)
        covered = int(coverage.get("covered_steps", 0) or 0)
        ambiguous = int(coverage.get("ambiguous_step_count", 0) or 0)
        coverage_ok = expected == covered and ambiguous == 0
        if not coverage_ok:
            return [str(issue) for issue in (issues or []) if issue]

        false_missing_markers = (
            "missing step definition",
            "missing step definitions",
            "missing step implementation",
            "no step definitions are present",
            "none of the required cucumber step patterns are implemented",
            "missing given",
            "missing when",
            "missing then",
            "duplicate required step",
            "only one function is declared",
            "cucumber expects identical step text",
            "provided code fragment",
            "not visible in this fragment",
            "file is truncated",
            "truncated in the excerpt",
            "ellipsis present",
            "ends mid-catch",
        )

        filtered: list[str] = []
        for raw_issue in issues or []:
            issue = str(raw_issue).strip()
            if not issue:
                continue
            lowered = issue.lower()
            if any(marker in lowered for marker in false_missing_markers):
                continue
            filtered.append(issue)
        return filtered


    # Máximo de RE-EXECUÇÕES do Docker (mesmo código) em falha de infra transitória.
    _INFRA_DOCKER_RETRIES = 1
    # Sinais de suíte pesada/lenta (browser/Selenium ou multi-container/DB): precisam
    # de mais tempo de Docker (startup de Chrome / build+up de docker-compose).
    _HEAVY_SUITE_MARKERS = (
        "selenium", "chrome", "webdriver", "geckodriver", "capybara",
        "playwright", "puppeteer", "docker-compose", "docker compose",
        "mongo", "postgres", "mysql", "mariadb",
    )

    def _docker_timeout_for(self, plan: Any) -> int:
        """Timeout de Docker adaptativo: suítes de browser/multi-container ganham mais
        tempo. Timeout curto demais vira `infra_timeout` (que era mal-atribuído ao
        modelo). Não reduz o default; só amplia para as suítes reconhecidamente lentas."""
        base = int(self.docker_timeout)
        try:
            haystack = " ".join(plan.docker_commands or []).lower()
            deps = (getattr(plan, "deps_context", "") or "").lower()
            if any(m in haystack or m in deps for m in self._HEAVY_SUITE_MARKERS):
                return max(base, 1200)
        except Exception:
            pass
        return base

    @staticmethod
    def _is_docker_infra_failure(docker_result: dict) -> bool:
        """Falha de INFRA transitória (não do código): timeout, docker daemon, rede,
        porta ocupada. Regenerar o código nesses casos é desperdício de tentativa."""
        if not isinstance(docker_result, dict):
            return False
        if docker_result.get("returncode") in (-1, -2):  # timeout / erro de execução
            return True
        full = str(docker_result.get("full_log", "") or "").lower()
        return any(
            marker in full
            for marker in (
                "[timeout",
                "connection refused",
                "address already in use",
                "cannot connect to the docker daemon",
                "error while dialing",
            )
        )

    def _run_docker_with_infra_retry(self, commands: List[str], cwd: str, timeout: int) -> dict:
        """Executa o Docker; em falha de INFRA transitória, RE-EXECUTA o MESMO código
        (sem regenerar) até `_INFRA_DOCKER_RETRIES` vezes. Infra não é culpa do código —
        regenerar seria queimar uma tentativa de modelo à toa (era o que acontecia com
        alkiln/vinjatovix)."""
        result = run_docker(commands, cwd=cwd, timeout=timeout)
        retries = 0
        while retries < self._INFRA_DOCKER_RETRIES and self._is_docker_infra_failure(result):
            retries += 1
            log.warning(
                f"  │  ⏳ Falha de infra no Docker (timeout/rede/daemon) — re-executando a "
                f"MESMA saída ({retries}/{self._INFRA_DOCKER_RETRIES}, sem regenerar código)..."
            )
            result = run_docker(commands, cwd=cwd, timeout=timeout)
        return result

    @staticmethod
    def _state_best_attempt_summary(state: PipelineState) -> Optional[dict[str, Any]]:
        metrics = state.get("best_cucumber_metrics")
        if not has_cucumber_metrics(metrics):
            return None
        return {
            "attempt": state.get("best_attempt"),
            "passed": False,
            "returncode": 1,
            "cucumber_metrics": metrics,
            "effectiveness": state.get("best_effectiveness"),
        }

    def _apply_best_attempt_result(
        self,
        result: dict[str, Any],
        best_attempt: Optional[dict[str, Any]],
        *,
        best_code: Optional[str] = None,
    ) -> bool:
        """Make a failed result report the best observable attempt consistently."""
        if not best_attempt:
            return False

        metrics = cucumber_metrics_from_attempt(best_attempt)
        if not has_cucumber_metrics(metrics):
            return False

        best_key = attempt_selection_key(best_attempt)
        current_summary = {
            "attempt": result.get("attempts"),
            "passed": result.get("success") is True,
            "returncode": 0 if result.get("success") else 1,
            "cucumber_metrics": result.get("cucumber_metrics") or {},
        }
        current_key = (
            attempt_selection_key(current_summary)
            if attempt_has_observable_execution(current_summary)
            else (-1,)
        )
        final_code_empty = not str(result.get("final_code") or "").strip()
        metrics_empty = not has_cucumber_metrics(result.get("cucumber_metrics"))
        should_apply = best_key > current_key or final_code_empty or metrics_empty
        if result.get("success") and not should_apply:
            return False
        if not should_apply:
            return False

        if best_code is None:
            best_code = read_attempt_code(best_attempt)

        counts = cucumber_metric_counts(metrics)
        if best_code:
            result["final_code"] = best_code
            result["best_code"] = best_code

        result["best_attempt"] = best_attempt.get("attempt")
        result["best_cucumber_metrics"] = metrics
        result["best_scenarios_passed"] = counts["scenarios_passed"]
        result["best_scenarios_total"] = counts["scenarios_total"]
        result["best_steps_passed"] = counts["steps_passed"]
        result["best_steps_total"] = counts["steps_total"]
        result["cucumber_metrics"] = metrics
        result["scenarios_passed"] = counts["scenarios_passed"]
        result["scenarios_total"] = counts["scenarios_total"]
        result["steps_passed"] = counts["steps_passed"]
        result["steps_total"] = counts["steps_total"]
        result["has_undefined_steps"] = (
            ((metrics.get("steps") or {}).get("undefined", 0) > 0)
            or ((metrics.get("scenarios") or {}).get("undefined", 0) > 0)
        )
        result["has_failed_steps"] = (
            ((metrics.get("steps") or {}).get("failed", 0) > 0)
            or ((metrics.get("scenarios") or {}).get("failed", 0) > 0)
        )
        result["all_steps_passed"] = (
            counts["steps_total"] > 0
            and counts["steps_passed"] == counts["steps_total"]
            and not result["has_undefined_steps"]
            and not result["has_failed_steps"]
        )

        if cucumber_metrics_passed(metrics):
            result["success"] = True
            result["error"] = None

        effectiveness = best_attempt.get("effectiveness")
        if effectiveness is not None:
            result["effectiveness"] = effectiveness

        result["reverted_to_best"] = True
        return True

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
            state_best = self._state_best_attempt_summary(state)
            restored = self._apply_best_attempt_result(
                result,
                state_best,
                best_code=state.get("best_code"),
            )
            if not restored:
                restored = self._apply_best_attempt_result(
                    result,
                    select_best_attempt(result.get("attempts_log")),
                )
            if restored:
                log.info(
                    f"  ↩️  Resultado final revertido para a melhor tentativa "
                    f"(#{result.get('best_attempt')}, "
                    f"{result.get('scenarios_passed', 0)}/"
                    f"{result.get('scenarios_total', 0)} cenários, "
                    f"{result.get('steps_passed', 0)}/"
                    f"{result.get('steps_total', 0)} steps)."
                )
            if result.get("effectiveness") is None and result["attempts_log"]:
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
        result["rag_debug"] = [
            attempt.get("rag_debug")
            for attempt in result.get("attempts_log") or []
            if isinstance(attempt, dict) and isinstance(attempt.get("rag_debug"), dict)
        ]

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

        attach_tool_trace(result)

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
            tool_trace_path = self.trajectory_saver.save_tool_trace(
                model_name=trajectory_model,
                repository=repo,
                scenario_name=snapshot.get("scenario_name", "unknown"),
                tool_trace=result.get("tool_trace") or {},
            )
            result["replay"]["tool_trace_path"] = str(tool_trace_path)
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
    def _finalize_rag_debug_payload(
        payload: dict[str, Any],
        *,
        attempt: int,
        phase: str,
        correction_strategy: Optional[str],
        agent_name: str,
        agent_context: str,
    ) -> dict[str, Any]:
        finalized = dict(payload or {})
        finalized["attempt"] = attempt
        finalized["phase"] = phase
        finalized["correction_strategy"] = correction_strategy
        finalized["agent_name"] = agent_name
        finalized["agent_context"] = agent_context or ""
        finalized["agent_context_chars"] = len(agent_context or "")
        finalized["passed_to_agent"] = bool(agent_context)
        finalized["captured_at"] = datetime.now().isoformat()
        return finalized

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
            "truncated_code",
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
            "=== PRE-EXECUTION GATE FAILURE ===",
            "",
            "Stage summary:",
        ]
        for stage in gate_result.get("stages", []):
            status = "PASS" if stage.get("passed") else "FAIL"
            lines.append(f"- [{status}] {stage.get('name')}: {stage.get('summary')}")

        lines.append("")
        lines.append("Blocking reasons:")
        for reason in gate_result.get("blocking_reasons", []):
            lines.append(f"- [{reason['stage']}] {reason['message']}")
            for issue in reason.get("issues", []):
                lines.append(f"  - {issue}")
            for missing_step in reason.get("missing_steps", []):
                lines.append(f"  - missing_step: {missing_step}")
            patterns = reason.get("patterns", [])
            if patterns:
                lines.append(f"  - extracted_patterns: {patterns[:10]}")

        lines.append("")
        lines.append("⚠️ Docker will not run until the code passes the local gate.")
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
        if category in {"cucumber_data_table", "qavajs_data_table"}:
            return "cucumber_data_table"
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

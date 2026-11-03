"""Reranking local de candidatos de patch com sinais explicáveis."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.core.diff_system import compute_similarity
from src.core.language_validators import node_low_fidelity_sut_fake_hits
from src.core.pre_execution_gate import run_pre_execution_gate
from src.utils.code_extractor import contains_generation_artifacts, sanitize_code_artifacts


_STRATEGY_PRIOR = {
    "search_replace": 4.0,
    "json_diff": 2.0,
    "full_regeneration": 0.0,
}


@dataclass(frozen=True)
class PatchCandidate:
    """Representa um candidato de patch já materializado em código."""

    strategy: str
    code: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RankedPatchCandidate:
    """Candidato ranqueado com score total e decomposição dos sinais."""

    strategy: str
    code: str
    total_score: float
    score_breakdown: Dict[str, float]
    gate_result: Dict[str, Any]
    similarity: float
    changed_lines: int
    changed_line_ranges: List[Dict[str, int]]
    line_hint: Optional[int]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "total_score": round(self.total_score, 3),
            "score_breakdown": {
                key: round(value, 3)
                for key, value in self.score_breakdown.items()
            },
            "similarity": round(self.similarity, 4),
            "changed_lines": self.changed_lines,
            "changed_line_ranges": self.changed_line_ranges,
            "line_hint": self.line_hint,
            "metadata": self.metadata,
            "gate_result": {
                "should_skip_docker": self.gate_result.get("should_skip_docker"),
                "primary_blocker": self.gate_result.get("primary_blocker"),
                "step_coverage": self.gate_result.get("step_coverage"),
                "syntax": self.gate_result.get("syntax"),
                "language": self.gate_result.get("language"),
                "compilation": self.gate_result.get("compilation"),
                "blocking_reasons": self.gate_result.get("blocking_reasons"),
                "auto_fixes_applied": self.gate_result.get("auto_fixes_applied"),
            },
        }


def _extract_error_line_hint(error_log: str) -> Optional[int]:
    if not error_log:
        return None

    match = re.search(r"(?:line|linha)\s+(\d+)", error_log, re.IGNORECASE)
    if not match:
        match = re.search(r":(\d+):\d+", error_log)
    if not match:
        return None

    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _compute_changed_line_ranges(base_code: str, candidate_code: str) -> tuple[int, List[Dict[str, int]]]:
    base_lines = (base_code or "").splitlines()
    candidate_lines = (candidate_code or "").splitlines()
    matcher = difflib.SequenceMatcher(None, base_lines, candidate_lines)

    changed_lines = 0
    ranges: List[Dict[str, int]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        changed_lines += max(i2 - i1, j2 - j1)
        start = i1 + 1
        end = max(i2, i1 + 1)
        ranges.append({"start": start, "end": end})

    return changed_lines, ranges


def _score_localization(line_hint: Optional[int], changed_ranges: List[Dict[str, int]]) -> float:
    if line_hint is None or not changed_ranges:
        return 0.0

    distances = []
    for changed_range in changed_ranges:
        start = changed_range["start"]
        end = changed_range["end"]
        if start <= line_hint <= end:
            distances.append(0)
        else:
            distances.append(min(abs(line_hint - start), abs(line_hint - end)))

    if not distances:
        return 0.0

    distance = min(distances)
    if distance == 0:
        return 8.0
    if distance <= 3:
        return 6.0
    if distance <= 10:
        return 3.5
    if distance <= 25:
        return 1.5
    return -1.5


def _distance_to_changed_ranges(line_hint: Optional[int], changed_ranges: List[Dict[str, int]]) -> Optional[int]:
    if line_hint is None or not changed_ranges:
        return None

    distances = []
    for changed_range in changed_ranges:
        start = changed_range["start"]
        end = changed_range["end"]
        if start <= line_hint <= end:
            distances.append(0)
        else:
            distances.append(min(abs(line_hint - start), abs(line_hint - end)))
    return min(distances) if distances else None


def _extract_forbidden_modules(metadata: Dict[str, Any]) -> List[str]:
    raw_modules = metadata.get("forbidden_modules") or metadata.get("missing_modules") or []
    if isinstance(raw_modules, str):
        raw_modules = [raw_modules]
    modules: List[str] = []
    for raw in raw_modules:
        module = str(raw or "").strip()
        if module and module not in modules:
            modules.append(module)
    return modules


def _find_forbidden_module_hits(code: str, forbidden_modules: List[str]) -> List[str]:
    if not code or not forbidden_modules:
        return []

    hits: List[str] = []
    for module in sorted(forbidden_modules, key=len, reverse=True):
        if module not in code:
            continue
        if any(existing.startswith(module) for existing in hits):
            continue
        hits.append(module)
    return hits


def _looks_like_fake_system_under_test(code: str) -> bool:
    hits = node_low_fidelity_sut_fake_hits(code or "")
    if not hits:
        return False
    strong_markers = (
        "local Express app",
        "simulated/in-memory system under test",
        "local memory instead of the real app state",
        "fabricates an HTTP response object",
    )
    descriptions = [desc for desc, _line, _pattern in hits]
    if any(any(marker in desc for marker in strong_markers) for desc in descriptions):
        return True
    return len(descriptions) >= 2


def rank_patch_candidates(
    *,
    base_code: str,
    candidates: List[PatchCandidate],
    language: str,
    expected_steps: Optional[List[str]] = None,
    file_extension: Optional[str] = None,
    error_log: Optional[str] = None,
    snapshot_path: Optional[str] = None,
    target_file: Optional[str] = None,
    scenario_name: Optional[str] = None,
    enable_host_project_checks: bool = False,
) -> List[RankedPatchCandidate]:
    """Ranqua candidatos usando sinais locais antes do Docker."""

    ranked: List[RankedPatchCandidate] = []
    line_hint = _extract_error_line_hint(error_log or "")

    for candidate in candidates:
        sanitized_code = sanitize_code_artifacts(candidate.code or "")
        gate_result = run_pre_execution_gate(
            code=sanitized_code,
            language=language,
            expected_steps=expected_steps or [],
            file_extension=file_extension,
            snapshot_path=snapshot_path,
            target_file=target_file,
            scenario_name=scenario_name,
            enable_host_project_checks=enable_host_project_checks,
            persist_auto_fixes=False,
            write_candidate_for_project_checks=enable_host_project_checks,
        )
        candidate_code = gate_result.get("final_code") or sanitized_code
        similarity = compute_similarity(base_code or "", candidate_code)
        changed_lines, changed_ranges = _compute_changed_line_ranges(base_code or "", candidate_code)

        coverage = gate_result.get("step_coverage", {})
        coverage_ratio = float(coverage.get("coverage_ratio", 0.0) or 0.0)
        expected_step_count = int(coverage.get("expected_steps", 0) or 0)
        covered_step_count = int(coverage.get("covered_steps", 0) or 0)
        detected_step_count = int(coverage.get("detected_step_definitions", 0) or 0)
        ambiguous_step_count = int(coverage.get("ambiguous_step_count", 0) or 0)
        duplicate_pattern_count = int(coverage.get("duplicate_pattern_count", 0) or 0)
        syntax = gate_result.get("syntax", {})
        syntax_errors = int(syntax.get("errors", 0) or 0)
        language_result = gate_result.get("language", {})
        compilation = gate_result.get("compilation", {})
        auto_fixes = gate_result.get("auto_fixes_applied", [])
        blocking_reasons = gate_result.get("blocking_reasons", [])
        compilation_signal = compilation.get("compilation")
        forbidden_modules = _extract_forbidden_modules(candidate.metadata)
        forbidden_module_hits = _find_forbidden_module_hits(candidate_code, forbidden_modules)
        fake_sut = _looks_like_fake_system_under_test(candidate_code)

        score_breakdown: Dict[str, float] = {
            "coverage_ratio": coverage_ratio * 45.0,
            "full_coverage_bonus": (
                15.0
                if covered_step_count == expected_step_count
                and expected_step_count > 0
                else 0.0
            ),
            "collapsed_step_defs_penalty": (
                -6.0 * (expected_step_count - detected_step_count)
                if expected_step_count > 1
                and covered_step_count == expected_step_count
                and 0 < detected_step_count < expected_step_count
                else 0.0
            ),
            "ambiguous_steps": -30.0 * ambiguous_step_count,
            "duplicate_patterns": -8.0 * duplicate_pattern_count,
            "syntax": 8.0 if syntax_errors == 0 else -(12.0 * syntax_errors),
            "language": 12.0 if language_result.get("valid") else -18.0,
            "compilation": 12.0 if compilation_signal is True else (0.0 if compilation_signal is None else -18.0),
            "small_scope": similarity * 12.0,
            "strategy_prior": _STRATEGY_PRIOR.get(candidate.strategy, 0.0),
            "localization": _score_localization(line_hint, changed_ranges),
            "auto_fix_penalty": -1.0 * len(auto_fixes),
            "gate_blockers": -10.0 * len(blocking_reasons),
            "forbidden_modules": -24.0 * len(forbidden_module_hits),
            "fake_system_under_test": -18.0 if fake_sut else 0.0,
        }

        if not candidate_code.strip():
            score_breakdown["empty_code_penalty"] = -100.0
        if candidate_code.strip() == (base_code or "").strip():
            score_breakdown["no_op_penalty"] = -80.0
        if contains_generation_artifacts(candidate_code):
            score_breakdown["artifact_penalty"] = -60.0
        if similarity < 0.35 and changed_lines > 20:
            score_breakdown["large_patch_penalty"] = -6.0

        total_score = sum(score_breakdown.values())
        candidate_metadata = dict(candidate.metadata)
        if forbidden_module_hits:
            candidate_metadata["forbidden_module_hits"] = forbidden_module_hits
        if fake_sut:
            candidate_metadata["quality_warning"] = "possible_system_under_test_fake"
        ranked.append(
            RankedPatchCandidate(
                strategy=candidate.strategy,
                code=candidate_code,
                total_score=total_score,
                score_breakdown=score_breakdown,
                gate_result=gate_result,
                similarity=similarity,
                changed_lines=changed_lines,
                changed_line_ranges=changed_ranges,
                line_hint=line_hint,
                metadata=candidate_metadata,
            )
        )

    ranked.sort(
        key=lambda candidate: (
            candidate.total_score,
            candidate.score_breakdown.get("coverage_ratio", 0.0),
            candidate.similarity,
        ),
        reverse=True,
    )
    return ranked


def rank_generation_candidates(
    *,
    candidates: List[PatchCandidate],
    language: str,
    expected_steps: Optional[List[str]] = None,
    file_extension: Optional[str] = None,
    snapshot_path: Optional[str] = None,
    target_file: Optional[str] = None,
    scenario_name: Optional[str] = None,
    enable_host_project_checks: bool = False,
    forbidden_modules: Optional[List[str]] = None,
) -> List[RankedPatchCandidate]:
    """Ranqueia candidatos de GERAÇÃO (best-of-N) por qualidade absoluta do gate.

    Diferente de rank_patch_candidates (correção), NÃO usa sinais relativos a um
    base_code (similaridade, localização de linha, no-op, strategy_prior) — que
    não fazem sentido quando não há código anterior. Usa apenas os sinais de
    qualidade absolutos do pre_execution_gate: cobertura de steps, sintaxe,
    linguagem, compilação, ambiguidade/duplicatas, módulos proibidos e SUT fake.
    Não executa Docker.

    Literatura: Agentless §3.3 (Xia et al., 2024) e S* (2025) — amostragem
    múltipla de candidatos + seleção por sinais de qualidade.
    """
    ranked: List[RankedPatchCandidate] = []
    forbidden = list(forbidden_modules or [])

    for candidate in candidates:
        sanitized_code = sanitize_code_artifacts(candidate.code or "")
        gate_result = run_pre_execution_gate(
            code=sanitized_code,
            language=language,
            expected_steps=expected_steps or [],
            file_extension=file_extension,
            snapshot_path=snapshot_path,
            target_file=target_file,
            scenario_name=scenario_name,
            enable_host_project_checks=enable_host_project_checks,
            persist_auto_fixes=False,
            write_candidate_for_project_checks=enable_host_project_checks,
        )
        candidate_code = gate_result.get("final_code") or sanitized_code

        coverage = gate_result.get("step_coverage", {})
        coverage_ratio = float(coverage.get("coverage_ratio", 0.0) or 0.0)
        expected_step_count = int(coverage.get("expected_steps", 0) or 0)
        covered_step_count = int(coverage.get("covered_steps", 0) or 0)
        detected_step_count = int(coverage.get("detected_step_definitions", 0) or 0)
        ambiguous_step_count = int(coverage.get("ambiguous_step_count", 0) or 0)
        duplicate_pattern_count = int(coverage.get("duplicate_pattern_count", 0) or 0)
        syntax = gate_result.get("syntax", {})
        syntax_errors = int(syntax.get("errors", 0) or 0)
        language_result = gate_result.get("language", {})
        compilation = gate_result.get("compilation", {})
        auto_fixes = gate_result.get("auto_fixes_applied", [])
        blocking_reasons = gate_result.get("blocking_reasons", [])
        compilation_signal = compilation.get("compilation")
        merged_forbidden = _extract_forbidden_modules(
            {**candidate.metadata, "forbidden_modules": forbidden}
        )
        forbidden_module_hits = _find_forbidden_module_hits(candidate_code, merged_forbidden)
        fake_sut = _looks_like_fake_system_under_test(candidate_code)

        score_breakdown: Dict[str, float] = {
            "coverage_ratio": coverage_ratio * 45.0,
            "full_coverage_bonus": (
                15.0
                if covered_step_count == expected_step_count and expected_step_count > 0
                else 0.0
            ),
            "collapsed_step_defs_penalty": (
                -6.0 * (expected_step_count - detected_step_count)
                if expected_step_count > 1
                and covered_step_count == expected_step_count
                and 0 < detected_step_count < expected_step_count
                else 0.0
            ),
            "ambiguous_steps": -30.0 * ambiguous_step_count,
            "duplicate_patterns": -8.0 * duplicate_pattern_count,
            "syntax": 8.0 if syntax_errors == 0 else -(12.0 * syntax_errors),
            "language": 12.0 if language_result.get("valid") else -18.0,
            "compilation": 12.0 if compilation_signal is True else (0.0 if compilation_signal is None else -18.0),
            "gate_blockers": -10.0 * len(blocking_reasons),
            "auto_fix_penalty": -1.0 * len(auto_fixes),
            "forbidden_modules": -24.0 * len(forbidden_module_hits),
            "fake_system_under_test": -18.0 if fake_sut else 0.0,
        }
        if not candidate_code.strip():
            score_breakdown["empty_code_penalty"] = -100.0
        if contains_generation_artifacts(candidate_code):
            score_breakdown["artifact_penalty"] = -60.0

        total_score = sum(score_breakdown.values())
        candidate_metadata = dict(candidate.metadata)
        if forbidden_module_hits:
            candidate_metadata["forbidden_module_hits"] = forbidden_module_hits
        if fake_sut:
            candidate_metadata["quality_warning"] = "possible_system_under_test_fake"

        ranked.append(
            RankedPatchCandidate(
                strategy=candidate.strategy,
                code=candidate_code,
                total_score=total_score,
                score_breakdown=score_breakdown,
                gate_result=gate_result,
                similarity=1.0,
                changed_lines=0,
                changed_line_ranges=[],
                line_hint=None,
                metadata=candidate_metadata,
            )
        )

    ranked.sort(
        key=lambda candidate: (
            candidate.total_score,
            candidate.score_breakdown.get("coverage_ratio", 0.0),
        ),
        reverse=True,
    )
    return ranked


def summarize_patch_attempts(attempts_log: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Resume métricas de reranking/localização a partir do attempts_log."""

    ranked_attempts = [
        attempt for attempt in (attempts_log or [])
        if attempt.get("patch_ranking")
    ]
    if not ranked_attempts:
        return {
            "reranked_attempts": 0,
            "avg_candidates_per_ranked_attempt": 0.0,
            "avg_selected_score": 0.0,
            "avg_selected_similarity": 0.0,
            "avg_selected_changed_lines": 0.0,
            "selected_gate_pass_rate": 0.0,
            "selected_execution_pass_rate": 0.0,
            "selected_full_coverage_rate": 0.0,
            "selected_exact_line_hit_rate": 0.0,
            "selected_radius_10_line_hit_rate": 0.0,
            "line_hint_attempts": 0,
            "selected_strategy_counts": {},
            "selected_strategy_rates": {},
            "avg_top1_margin": 0.0,
        }

    selected_candidates = [attempt["patch_ranking"][0] for attempt in ranked_attempts]
    candidate_counts = [len(attempt["patch_ranking"]) for attempt in ranked_attempts]

    selected_strategy_counts: Dict[str, int] = {}
    selected_scores: List[float] = []
    selected_similarities: List[float] = []
    selected_changed_lines: List[int] = []
    top1_margins: List[float] = []
    gate_pass_count = 0
    execution_pass_count = 0
    full_coverage_count = 0
    line_hint_attempts = 0
    exact_line_hits = 0
    radius_10_hits = 0

    for attempt in ranked_attempts:
        ranking = attempt["patch_ranking"]
        selected = ranking[0]
        strategy = str(selected.get("strategy", "unknown"))
        selected_strategy_counts[strategy] = selected_strategy_counts.get(strategy, 0) + 1

        selected_scores.append(float(selected.get("total_score", 0.0) or 0.0))
        selected_similarities.append(float(selected.get("similarity", 0.0) or 0.0))
        selected_changed_lines.append(int(selected.get("changed_lines", 0) or 0))

        if len(ranking) > 1:
            runner_up_score = float(ranking[1].get("total_score", 0.0) or 0.0)
            top1_margins.append(float(selected.get("total_score", 0.0) or 0.0) - runner_up_score)

        gate_result = selected.get("gate_result") or {}
        if not gate_result.get("should_skip_docker", True):
            gate_pass_count += 1
        if attempt.get("passed") is True:
            execution_pass_count += 1

        step_coverage = gate_result.get("step_coverage") or {}
        expected_steps = int(step_coverage.get("expected_steps", 0) or 0)
        covered_steps = int(step_coverage.get("covered_steps", 0) or 0)
        if expected_steps > 0 and covered_steps == expected_steps:
            full_coverage_count += 1

        line_hint = selected.get("line_hint")
        changed_ranges = selected.get("changed_line_ranges") or []
        distance = _distance_to_changed_ranges(line_hint, changed_ranges)
        if distance is not None:
            line_hint_attempts += 1
            if distance == 0:
                exact_line_hits += 1
            if distance <= 10:
                radius_10_hits += 1

    reranked_attempts_count = len(ranked_attempts)
    selected_strategy_rates = {
        strategy: count / reranked_attempts_count
        for strategy, count in selected_strategy_counts.items()
    }

    return {
        "reranked_attempts": reranked_attempts_count,
        "avg_candidates_per_ranked_attempt": sum(candidate_counts) / reranked_attempts_count,
        "avg_selected_score": sum(selected_scores) / reranked_attempts_count,
        "avg_selected_similarity": sum(selected_similarities) / reranked_attempts_count,
        "avg_selected_changed_lines": sum(selected_changed_lines) / reranked_attempts_count,
        "selected_gate_pass_rate": gate_pass_count / reranked_attempts_count,
        "selected_execution_pass_rate": execution_pass_count / reranked_attempts_count,
        "selected_full_coverage_rate": full_coverage_count / reranked_attempts_count,
        "selected_exact_line_hit_rate": (
            exact_line_hits / line_hint_attempts if line_hint_attempts else 0.0
        ),
        "selected_radius_10_line_hit_rate": (
            radius_10_hits / line_hint_attempts if line_hint_attempts else 0.0
        ),
        "line_hint_attempts": line_hint_attempts,
        "selected_strategy_counts": selected_strategy_counts,
        "selected_strategy_rates": selected_strategy_rates,
        "avg_top1_margin": (
            sum(top1_margins) / len(top1_margins) if top1_margins else 0.0
        ),
    }

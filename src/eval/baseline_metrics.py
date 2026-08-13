"""
Coleta de métricas no formato do baseline gwt-llms-research (CSV plano).

Produz, por execução (result do Pipeline.run + snapshot de entrada), uma linha
com exatamente as colunas do baseline, para comparação direta:

  repository, snapshot, language, model, prompt_type, cost_usd, input_tokens,
  output_tokens, code_valid, compiled, test_executed, metrics_available,
  functional_success, command_success, has_timeout, execution_error,
  execution_category, steps_passed, steps_failed, steps_total, scenarios_passed,
  scenarios_failed, scenarios_total, repro_precision, repro_recall, repro_f1,
  eval_composite_score, eval_verdict, score_step_coverage,
  score_ecosystem_consistency, score_syntax_signal, score_command_alignment,
  score_outcome_verification

- Custo: CONSOLIDADO por trajetória (planning + todas as tentativas + best-of-N +
  correção), via llm_costs.summarize_pipeline_cost(result)["total"].
- rubric_v2: determinística (sem LLM), conforme a spec (5 sinais ponderados).
- repro: reusa effectiveness (precision/recall/f1 de chamadas de função).
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.effectiveness import collect_reproduction_metrics
from src.core.best_attempt import (
    attempt_has_observable_execution,
    attempt_selection_key,
    cucumber_metrics_from_attempt,
    cucumber_metric_counts,
    has_cucumber_metrics,
    read_attempt_code,
    select_best_attempt,
)
from src.core.llm_costs import summarize_pipeline_cost
from src.core.step_coverage import compute_step_coverage
from src.core.tool_trace import csv_tool_trace_fields
from src.utils.cucumber_parser import cucumber_metrics_passed
from src.utils.logger import log

# Valor fixo: o brin-ai é agêntico (não há cot/one_shot/zero_shot).
PROMPT_TYPE = "agentic"

_LLM_COST_CSV_COLUMNS = [
    "llm_transactions",
    "llm_transactions_with_cost",
    "llm_missing_cost_transactions",
    "llm_model_calls",
    "visible_input_tokens",
    "visible_output_tokens",
    "visible_total_tokens",
    "planning_agent_cost_usd",
    "planning_agent_input_tokens",
    "planning_agent_output_tokens",
    "planning_agent_model_calls",
    "generation_agent_cost_usd",
    "generation_agent_input_tokens",
    "generation_agent_output_tokens",
    "generation_agent_model_calls",
    "correction_agent_cost_usd",
    "correction_agent_input_tokens",
    "correction_agent_output_tokens",
    "correction_agent_model_calls",
    "self_eval_cost_usd",
    "self_eval_input_tokens",
    "self_eval_output_tokens",
    "self_eval_model_calls",
]

_RAG_CSV_COLUMNS = [
    "rag_scores_by_attempt",
]

# Colunas na ORDEM exata do baseline gwt.
CSV_COLUMNS = [
    "repository", "snapshot", "language", "model", "prompt_type",
    "cost_usd", "input_tokens", "output_tokens",
    "code_valid", "compiled", "test_executed", "metrics_available",
    "functional_success", "command_success", "has_timeout",
    "execution_error", "execution_category",
    "steps_passed", "steps_failed", "steps_total",
    "scenarios_passed", "scenarios_failed", "scenarios_total",
    "repro_precision", "repro_recall", "repro_f1",
    "eval_composite_score", "eval_verdict",
    "score_step_coverage", "score_ecosystem_consistency", "score_syntax_signal",
    "score_command_alignment", "score_outcome_verification",
    # ── extras específicos do brin-ai (agêntico) — após as colunas do baseline ──
    "attempts", "winning_agent", "winning_strategy", "success_attempt",
    "rag_enabled", "rag_mode",
    *_RAG_CSV_COLUMNS,
    *_LLM_COST_CSV_COLUMNS,
    "tool_calls_total", "tool_sequence_full",
    "tool_sequence_by_stage", "tool_sequence_by_attempt",
    "best_attempt_tool_calls", "best_attempt_tool_sequence",
    "best_attempt_tools_by_agent",
]

# Pesos da rubric_v2 (spec).
_RUBRIC_WEIGHTS = {
    "step_coverage": 0.30,
    "ecosystem_consistency": 0.20,
    "syntax_signal": 0.15,
    "command_alignment": 0.10,
    "outcome_verification": 0.25,
}

# Categorias de erro consideradas INFRA (não é falha do modelo/código).
_INFRA_ERROR_CATEGORIES = {
    "timeout_error", "docker_daemon_error", "connection_refused",
    "port_in_use", "exec_timeout", "docker_error", "network_error",
    "infra_timeout", "infra_failure",
}
_INFRA_LOG_MARKERS = (
    "[timeout", "exited with code 17", "connection refused",
    "econnrefused", "cannot connect to the docker daemon",
    "port is already allocated",
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers de linguagem / código
# ─────────────────────────────────────────────────────────────────────────────

def _norm_lang(language: str, code: str = "") -> str:
    lang = (language or "").lower()
    if lang in ("nodejs", "node", "js"):
        return "typescript" if ("import " in code or ": " in code) else "javascript"
    return lang


def _final_code(result: Dict[str, Any]) -> str:
    return (result.get("final_code") or result.get("best_code") or "").strip()


def _reportable_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Return a shallow result copy aligned to the best observable attempt."""
    effective = dict(result or {})
    if effective.get("success"):
        return effective

    best = select_best_attempt(effective.get("attempts_log"))
    if not best:
        return effective

    best_metrics = cucumber_metrics_from_attempt(best)
    if not has_cucumber_metrics(best_metrics):
        return effective

    current_summary = {
        "attempt": effective.get("attempts"),
        "passed": effective.get("success") is True,
        "returncode": 0 if effective.get("success") else 1,
        "cucumber_metrics": effective.get("cucumber_metrics") or {},
    }
    current_key = (
        attempt_selection_key(current_summary)
        if attempt_has_observable_execution(current_summary)
        else (-1,)
    )
    best_key = attempt_selection_key(best)
    should_apply = (
        best_key > current_key
        or not _final_code(effective)
        or not has_cucumber_metrics(effective.get("cucumber_metrics"))
    )

    if best_key >= current_key:
        effective["reported_attempt"] = best

    if not should_apply:
        return effective

    counts = cucumber_metric_counts(best_metrics)
    code = effective.get("best_code") or read_attempt_code(best)
    if code:
        effective["final_code"] = code
        effective["best_code"] = code
    effective["best_attempt"] = best.get("attempt")
    effective["best_cucumber_metrics"] = best_metrics
    effective["cucumber_metrics"] = best_metrics
    effective["scenarios_passed"] = counts["scenarios_passed"]
    effective["scenarios_total"] = counts["scenarios_total"]
    effective["steps_passed"] = counts["steps_passed"]
    effective["steps_total"] = counts["steps_total"]
    if best.get("effectiveness") is not None:
        effective["effectiveness"] = best.get("effectiveness")
    effective["reverted_to_best"] = True
    return effective


def _snapshot_id(result: Dict[str, Any], snapshot: Dict[str, Any]) -> str:
    """Id do snapshot = nome do diretório do snapshot (ex.: 'data_table_a0f7f6ee').

    Deriva do target_file/snapshot_path: .../snapshots/<repo>/<SNAP_ID>/...
    """
    for key in ("id", "snapshot_id"):
        v = snapshot.get(key)
        if v:
            return str(v)
    repo = str(result.get("repository") or snapshot.get("repository") or "")
    for path in (snapshot.get("target_file"), snapshot.get("snapshot_path"), result.get("snapshot_path")):
        norm = str(path or "").replace("\\", "/").rstrip("/")
        if not norm:
            continue
        if repo and f"/{repo}/" in norm:
            seg = norm.split(f"/{repo}/", 1)[1].split("/", 1)[0]
            if seg:
                return seg
    # fallback: basename do snapshot_path (o diretório do snapshot)
    sp = str(snapshot.get("snapshot_path") or result.get("snapshot_path") or "").replace("\\", "/").rstrip("/")
    if sp:
        return sp.rsplit("/", 1)[-1]
    return str(result.get("scenario_name") or "?")


def _original_code(snapshot: Dict[str, Any]) -> str:
    files = snapshot.get("step_definitions_files") or []
    if not files:
        one = snapshot.get("snapshot_step_definition_file") or snapshot.get("step_definitions_file")
        if one:
            files = [one]
    parts = [f.get("content", "") for f in files if isinstance(f, dict) and f.get("content")]
    return "\n".join(parts).strip()


def _expected_steps(feature_content: str, scenario_name: str = "") -> List[str]:
    """Extrai os steps (Given/When/Then/And/But) do .feature. And/But herdam o tipo."""
    steps: List[str] = []
    if not feature_content:
        return steps
    kw_re = re.compile(r"^\s*(Given|When|Then|And|But)\s+(.*\S)\s*$", re.IGNORECASE)
    for raw in feature_content.splitlines():
        m = kw_re.match(raw)
        if m:
            steps.append(m.group(2).strip())
    return steps


# ─────────────────────────────────────────────────────────────────────────────
# rubric_v2 — sinais determinísticos (spec)
# ─────────────────────────────────────────────────────────────────────────────

def _score_step_coverage(code: str, language: str, expected_steps: List[str]) -> float:
    if not expected_steps:
        return 0.0
    try:
        cov = compute_step_coverage(expected_steps, code, _norm_lang(language, code))
        ratio = cov.get("coverage_ratio")
        if ratio is not None:
            return max(0.0, min(1.0, float(ratio)))
        expected = int(cov.get("expected_steps", len(expected_steps)) or 0)
        covered = int(cov.get("covered_steps", 0) or 0)
        return (covered / expected) if expected else 0.0
    except Exception:
        return 0.0


def _score_ecosystem_consistency(code: str, language: str) -> float:
    """Consistência com o ecossistema BDD da linguagem. Checagem LENIENTE (igual ao
    approach): a versão antiga exigia `Given(...) do` numa linha só (Ruby) e dava
    falso-0 em código válido que PASSAVA nos testes."""
    if not code:
        return 0.0
    lang = _norm_lang(language, code)
    low = code.lower()
    has_step_call = ("given(" in low or "when(" in low or "then(" in low)
    if lang == "java":
        has_anno = ("@given" in low or "@when" in low or "@then" in low)
        return 1.0 if (has_anno and "require(" not in low) else 0.0
    if lang == "ruby":
        return 1.0 if (has_step_call and "public class" not in low) else 0.0
    # typescript / javascript / nodejs
    return 1.0 if (has_step_call and "io.cucumber.java" not in low) else 0.0


def _score_syntax_signal(code: str, language: str) -> float:
    """Sinal de sintaxe plausível por linguagem. Para nodejs aceita `require` OU
    `import` — o dataset rotula TS-API como "nodejs" (CJS usa require, ESM/TS usa
    import); a versão antiga roteava nodejs→typescript (por causa de `: ` no código)
    e exigia só `import`, dando falso-0 em código CommonJS válido."""
    if not code:
        return 0.0
    lang = _norm_lang(language, code)
    balanced = code.count("{") == code.count("}")
    if lang == "java":
        return 1.0 if (balanced and "class " in code) else 0.0
    if lang == "ruby":
        return 1.0 if (re.search(r"\bdo\b", code) and re.search(r"\bend\b", code)) else 0.0
    # nodejs / javascript / typescript
    return 1.0 if (balanced and ("require(" in code or "import " in code)) else 0.0


def _score_command_alignment(language: str, commands: List[str]) -> float:
    lang = _norm_lang(language)
    expected = {
        "java": ("mvn", "gradle"),
        "ruby": ("bundle", "rake", "cucumber"),
        "typescript": ("npm", "yarn", "pnpm", "node", "docker-compose", "docker compose"),
        "javascript": ("npm", "yarn", "pnpm", "node", "docker-compose", "docker compose"),
    }.get(lang, ())
    if commands:
        joined = " ".join(str(c) for c in commands).lower()
        if expected:
            return 1.0 if any(tok in joined for tok in expected) else 0.0
        return 0.5
    # Sem comandos explícitos: o brin-ai sempre executa via o runner padrão do
    # ecossistema (Docker). Linguagem conhecida → alinhado (1.0); senão 0.5.
    return 1.0 if expected else 0.5


def _score_outcome_verification(
    executed: bool, completed: bool,
    steps_passed: int, steps_total: int,
    scen_passed: int, scen_total: int,
    command_success: bool,
) -> float:
    if not executed or not completed:
        return 0.0
    if steps_total > 0:
        return max(0.0, min(1.0, steps_passed / steps_total))
    if scen_total > 0:
        return max(0.0, min(1.0, scen_passed / scen_total))
    return 1.0 if command_success else 0.0


def _verdict_from_score(score: float, hard_checks: Dict[str, bool]) -> str:
    """Veredito rubric_v3 (idêntico ao approach): só é `pass` se TODOS os
    hard-checks passam E o score ponderado >= 0.75."""
    if all(hard_checks.values()) and score >= 0.75:
        return "pass"
    if score >= 0.55:
        return "needs_review"
    return "fail"


# ─────────────────────────────────────────────────────────────────────────────
# Classificação de execução (flags + categoria)
# ─────────────────────────────────────────────────────────────────────────────

def _winning_attempt(result: Dict[str, Any]) -> tuple:
    """(agente, estratégia, nº-da-tentativa) da tentativa que PASSOU o teste.

    O agente é definido pela FASE: 'geração' → UnifiedStepsAgent (inclui a
    regeneração forçada), 'correção' → CorrectionAgent. Vazio se nada passou.
    """
    for a in result.get("attempts_log") or []:
        if not isinstance(a, dict):
            continue
        if a.get("passed") is not True and not cucumber_metrics_passed(
            cucumber_metrics_from_attempt(a)
        ):
            continue
        phase = str(a.get("phase") or "").lower()
        strat = str(a.get("correction_strategy") or "")
        if "corre" in phase:
            agent = "CorrectionAgent"
        elif "gera" in phase:
            agent = "UnifiedStepsAgent"
        else:
            agent = "UnifiedStepsAgent" if strat == "generation" else ("CorrectionAgent" if strat else "")
        return agent, strat, int(a.get("attempt") or 0)
    return "", "", 0


def _json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _float_scores(values: Any) -> list[float]:
    scores: list[float] = []
    if not isinstance(values, list):
        return scores
    for value in values:
        try:
            scores.append(round(float(value), 6))
        except (TypeError, ValueError):
            continue
    return scores


def _rag_debug_entries(result: Dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for attempt in result.get("attempts_log") or []:
        if not isinstance(attempt, dict):
            continue
        debug = attempt.get("rag_debug")
        if not isinstance(debug, dict):
            continue
        entry = dict(debug)
        entry.setdefault("attempt", attempt.get("attempt"))
        entry.setdefault("phase", attempt.get("phase"))
        entry.setdefault("correction_strategy", attempt.get("correction_strategy"))
        entries.append(entry)

    if entries:
        return entries

    for debug in result.get("rag_debug") or []:
        if isinstance(debug, dict):
            entries.append(dict(debug))
    return entries


def _rag_score_fields(result: Dict[str, Any]) -> Dict[str, str]:
    by_attempt: list[dict[str, Any]] = []

    for debug in _rag_debug_entries(result):
        agent_name = str(debug.get("agent_name") or "")
        phase = str(debug.get("phase") or "")
        attempt = int(debug.get("attempt") or 0)
        strategy = str(debug.get("correction_strategy") or "")
        used_scores = _float_scores(debug.get("used_scores"))
        by_attempt.append({
            "attempt": attempt,
            "phase": phase,
            "agent_name": agent_name,
            "correction_strategy": strategy,
            "purpose": debug.get("purpose"),
            "used_scores": used_scores,
        })

    return {
        "rag_scores_by_attempt": _json_cell(by_attempt),
    }


def _last_attempt(result: Dict[str, Any]) -> Dict[str, Any]:
    log_entries = result.get("attempts_log") or []
    for entry in reversed(log_entries):
        if isinstance(entry, dict):
            return entry
    return {}


def _classify(result: Dict[str, Any], code: str, cuke: Dict[str, Any]) -> Dict[str, Any]:
    metrics_success = cucumber_metrics_passed(cuke)
    success = bool(result.get("success")) or metrics_success
    reported = result.get("reported_attempt")
    last = reported if isinstance(reported, dict) else _last_attempt(result)
    attempts = result.get("attempts_log") or []

    # Timeout em qualquer tentativa (log ou returncode/categoria de infra).
    has_timeout = False
    for a in attempts:
        if not isinstance(a, dict):
            continue
        rc = a.get("returncode")
        tail = str(a.get("log_tail", "") or "").lower()
        reason = str(a.get("failure_reason", "") or "").lower()
        cat = str(((a.get("error_analysis") or {}).get("primary_category")) or "").lower()
        if rc in (-1,) or "timeout" in reason or "timeout" in cat:
            has_timeout = True
        if any(mk in tail for mk in _INFRA_LOG_MARKERS):
            has_timeout = has_timeout or ("timeout" in tail)

    scen = cuke.get("scenarios", {}) or {}
    steps = cuke.get("steps", {}) or {}
    metrics_available = bool(scen or steps)
    test_executed = metrics_available or any(
        isinstance(a, dict) and ("passed" in a or a.get("returncode") is not None)
        for a in attempts
    )
    code_valid = bool(code)
    eff = result.get("effectiveness") or {}
    compiled_signal = eff.get("compilation")
    compiled = bool(compiled_signal) if compiled_signal is not None else code_valid
    command_success = (last.get("returncode") == 0) if last.get("returncode") is not None else success
    functional_success = success

    # Categoria / erro.
    if success:
        return {
            "code_valid": code_valid, "compiled": compiled, "test_executed": test_executed,
            "metrics_available": metrics_available, "functional_success": True,
            "command_success": command_success, "has_timeout": has_timeout,
            "execution_error": "", "execution_category": "success",
        }

    reason = str(last.get("failure_reason", "") or "").lower()
    cat = str(((last.get("error_analysis") or {}).get("primary_category")) or "").lower()

    # ── execution_error = VOCABULÁRIO CONTROLADO (igual ao approach.error_tag) ──
    # NÃO propagar a categoria FINA de fault-localization (error_analysis) para o
    # output de avaliação. Ela é uma taxonomia interna, agêntica, e às vezes ERRADA
    # (ex.: `qavajs_data_table` casa a string `DataTable` — classe padrão do Cucumber
    # Java — e rotulava testes Java com uma categoria de um framework JavaScript).
    # O output de avaliação usa só um conjunto pequeno e estável de rótulos derivados
    # da classificação GROSSA (success / infrastructure_failure / model_failure).
    #
    # Infra (timeout/docker/rede) tem PRECEDÊNCIA sobre "no_code_generated": se o run
    # esbarrou em timeout/infra, a causa é de infraestrutura — não do modelo.
    if cat in _INFRA_ERROR_CATEGORIES or reason in _INFRA_ERROR_CATEGORIES or has_timeout:
        error = "exec_timeout" if has_timeout else "infrastructure_failure"
        category = "infrastructure_failure"
    elif not code:
        error, category = "no_code_generated", "model_failure"
    else:
        error, category = "model_failure", "model_failure"

    return {
        "code_valid": code_valid, "compiled": compiled, "test_executed": test_executed,
        "metrics_available": metrics_available, "functional_success": False,
        "command_success": command_success, "has_timeout": has_timeout,
        "execution_error": error, "execution_category": category,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Custo consolidado por trajetória
# ─────────────────────────────────────────────────────────────────────────────

def _bucket_int(bucket: Dict[str, Any], key: str, fallback: str | None = None) -> int:
    value = bucket.get(key)
    if (value is None or value == "") and fallback:
        value = bucket.get(fallback)
    return int(value or 0)


def _bucket_cost(bucket: Dict[str, Any]) -> float:
    return round(float(bucket.get("cost_usd", 0.0) or 0.0), 8)


def _agent_cost_fields(total: Dict[str, Any]) -> Dict[str, Any]:
    by_agent = total.get("by_agent") or {}
    if not isinstance(by_agent, dict):
        by_agent = {}

    aliases = {
        "planning_agent": "PlanningAgent",
        "generation_agent": "UnifiedStepsAgent",
        "correction_agent": "CorrectionAgent",
        "self_eval": "PipelineSelfEval",
    }
    fields: Dict[str, Any] = {}
    for prefix, agent_name in aliases.items():
        raw_bucket = by_agent.get(agent_name) or {}
        bucket = raw_bucket if isinstance(raw_bucket, dict) else {}
        fields[f"{prefix}_cost_usd"] = _bucket_cost(bucket)
        fields[f"{prefix}_input_tokens"] = _bucket_int(bucket, "input_tokens", "prompt_tokens")
        fields[f"{prefix}_output_tokens"] = _bucket_int(bucket, "output_tokens", "completion_tokens")
        fields[f"{prefix}_model_calls"] = _bucket_int(bucket, "model_calls")
    return fields


def _consolidated_cost(result: Dict[str, Any]) -> Dict[str, Any]:
    """Custo CONSOLIDADO da trajetória (planning + tentativas + best-of-N + correção).

    O custo por chamada já inclui o fallback de preço de llm_costs.MODEL_PRICES
    quando o provider (OpenRouter) não reporta cost.
    """
    try:
        total = summarize_pipeline_cost(result).get("total", {}) or {}
    except Exception:
        total = {}
    cost = {
        "cost_usd": float(total.get("cost_usd", 0.0) or 0.0),
        "input_tokens": _bucket_int(total, "input_tokens", "prompt_tokens"),
        "output_tokens": _bucket_int(total, "output_tokens", "completion_tokens"),
        "visible_input_tokens": _bucket_int(total, "visible_input_tokens", "prompt_tokens"),
        "visible_output_tokens": _bucket_int(total, "visible_output_tokens", "completion_tokens"),
        "visible_total_tokens": _bucket_int(total, "visible_total_tokens", "total_tokens"),
        "llm_transactions": _bucket_int(total, "transactions"),
        "llm_transactions_with_cost": _bucket_int(total, "transactions_with_cost"),
        "llm_missing_cost_transactions": _bucket_int(total, "missing_cost_transactions"),
        "llm_model_calls": _bucket_int(total, "model_calls"),
    }
    cost.update(_agent_cost_fields(total))
    return cost


# ─────────────────────────────────────────────────────────────────────────────
# Linha por execução
# ─────────────────────────────────────────────────────────────────────────────

def compute_row(result: Dict[str, Any], snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Computa uma linha do CSV baseline a partir de um pipeline result + snapshot."""
    result = _reportable_result(result)
    language = result.get("language") or snapshot.get("language") or "unknown"
    code = _final_code(result)
    cuke = result.get("cucumber_metrics") or {}
    scen = cuke.get("scenarios", {}) or {}
    steps = cuke.get("steps", {}) or {}

    flags = _classify(result, code, cuke)
    cost = _consolidated_cost(result)

    steps_passed = int(steps.get("passed", result.get("steps_passed", 0)) or 0)
    steps_total = int(steps.get("total", result.get("steps_total", 0)) or 0)
    steps_failed = int(steps.get("failed", max(0, steps_total - steps_passed)) or 0)
    scen_passed = int(scen.get("passed", result.get("scenarios_passed", 0)) or 0)
    scen_total = int(scen.get("total", result.get("scenarios_total", 0)) or 0)
    scen_failed = int(scen.get("failed", max(0, scen_total - scen_passed)) or 0)

    # ── repro — recalculada de forma AUTORITATIVA a partir do ground truth ──
    # SOMENTE os steps que o .feature do snapshot exige entram no cálculo: arquivos
    # de step definitions COMPARTILHADOS trazem steps a mais que NÃO devem contar.
    # Ground truth = feature_content + step_definition_matches + step_definitions_files;
    # alvo (original) = snapshot_step_definition_file. Ver core/effectiveness.
    feature = snapshot.get("feature_content", "") or result.get("feature_content", "")
    repro: Dict[str, Any] = {}
    if code:
        target = snapshot.get("snapshot_step_definition_file") or {}
        target_content = (
            target.get("content", "") if isinstance(target, dict) else ""
        ) or _original_code(snapshot)
        try:
            repro = collect_reproduction_metrics(
                generated_code=code,
                original_code=target_content,
                language=language,
                feature_content=feature,
                step_definition_matches=snapshot.get("step_definition_matches", []),
                step_definition_files=snapshot.get("step_definitions_files", []),
            ).get("reproduction", {})
        except Exception:
            repro = {}
    # Fallback defensivo: se o snapshot não trouxe ground truth, usa o que o
    # pipeline computou inline (que agora também usa o algoritmo correto).
    if not repro or not repro.get("step_definitions"):
        pipeline_repro = ((result.get("effectiveness") or {}).get("reproduction")) or {}
        if pipeline_repro.get("step_definitions"):
            repro = pipeline_repro
    # Sempre float em [0,1] (garantido por construção, não só pela matemática).
    repro_p = max(0.0, min(1.0, float(repro.get("avg_precision", 0.0) or 0.0)))
    repro_r = max(0.0, min(1.0, float(repro.get("avg_recall", 0.0) or 0.0)))
    repro_f1 = max(0.0, min(1.0, float(repro.get("avg_f1", 0.0) or 0.0)))

    # ── rubric_v3 (sinais determinísticos + hard-checks; igual ao approach) ──
    expected = _expected_steps(feature, result.get("scenario_name", ""))
    commands = snapshot.get("docker_commands") or result.get("docker_commands") or []

    sc_cov = _score_step_coverage(code, language, expected)
    sc_eco = _score_ecosystem_consistency(code, language)
    sc_syn = _score_syntax_signal(code, language)
    sc_cmd = _score_command_alignment(language, commands)
    sc_out = _score_outcome_verification(
        executed=flags["test_executed"], completed=flags["metrics_available"] or bool(result.get("success")),
        steps_passed=steps_passed, steps_total=steps_total,
        scen_passed=scen_passed, scen_total=scen_total,
        command_success=flags["command_success"],
    )
    composite = (
        sc_cov * _RUBRIC_WEIGHTS["step_coverage"]
        + sc_eco * _RUBRIC_WEIGHTS["ecosystem_consistency"]
        + sc_syn * _RUBRIC_WEIGHTS["syntax_signal"]
        + sc_cmd * _RUBRIC_WEIGHTS["command_alignment"]
        + sc_out * _RUBRIC_WEIGHTS["outcome_verification"]
    )

    # hard-checks: reprovam o veredito mesmo com score alto (rubric_v3).
    # "exact_step_count": um run que PASSOU funcionalmente tem, por definição, todos
    # os steps implementados — o Cucumber casou todos em runtime. A extração estática
    # de padrões é só um proxy e diverge por normalização (dava falso-fail em runs que
    # passavam, ex.: sritaj/alkiln). Então: sucesso funcional OU cobertura total do
    # feature. Steps EXTRAS de arquivos compartilhados não penalizam (só cobertura).
    exact_step_count = bool(flags["functional_success"]) or (sc_cov >= 1.0)
    tests_passed_when_executed = True
    if flags["test_executed"] and flags["metrics_available"]:
        tests_passed_when_executed = bool(flags["functional_success"])
    hard_checks = {
        "exact_step_count": exact_step_count,
        "minimum_step_coverage": bool(flags["functional_success"]) or sc_cov >= 0.80,
        "ecosystem_consistent": bool(flags["functional_success"]) or sc_eco >= 1.0,
        "tests_passed_when_executed": tests_passed_when_executed,
    }
    verdict = _verdict_from_score(composite, hard_checks)
    if not exact_step_count:
        verdict = "fail"

    snap_id = _snapshot_id(result, snapshot)
    win_agent, win_strategy, win_attempt = _winning_attempt(result)
    attempts = int(result.get("attempts") or len(result.get("attempts_log") or []) or 0)
    rag_enabled = bool(result.get("rag_enabled"))
    rag_mode = str(result.get("rag_mode") or ("rag_on" if rag_enabled else "rag_off"))
    tool_fields = csv_tool_trace_fields(result)
    rag_fields = _rag_score_fields(result)

    return {
        "repository": result.get("repository") or snapshot.get("repository") or "unknown",
        "snapshot": snap_id,
        "language": language,
        "model": result.get("model_name") or "unknown",
        "prompt_type": PROMPT_TYPE,
        "cost_usd": round(cost["cost_usd"], 8),
        "input_tokens": cost["input_tokens"],
        "output_tokens": cost["output_tokens"],
        **{key: cost.get(key, 0) for key in _LLM_COST_CSV_COLUMNS},
        "code_valid": flags["code_valid"],
        "compiled": flags["compiled"],
        "test_executed": flags["test_executed"],
        "metrics_available": flags["metrics_available"],
        "functional_success": flags["functional_success"],
        "command_success": flags["command_success"],
        "has_timeout": flags["has_timeout"],
        "execution_error": flags["execution_error"],
        "execution_category": flags["execution_category"],
        "steps_passed": steps_passed,
        "steps_failed": steps_failed,
        "steps_total": steps_total,
        "scenarios_passed": scen_passed,
        "scenarios_failed": scen_failed,
        "scenarios_total": scen_total,
        "repro_precision": round(repro_p, 4),
        "repro_recall": round(repro_r, 4),
        "repro_f1": round(repro_f1, 4),
        "eval_composite_score": round(composite, 4),
        "eval_verdict": verdict,
        "score_step_coverage": round(sc_cov, 4),
        "score_ecosystem_consistency": round(sc_eco, 4),
        "score_syntax_signal": round(sc_syn, 4),
        "score_command_alignment": round(sc_cmd, 4),
        "score_outcome_verification": round(sc_out, 4),
        # extras brin-ai
        "attempts": attempts,
        "winning_agent": win_agent,
        "winning_strategy": win_strategy,
        "success_attempt": win_attempt,
        "rag_enabled": rag_enabled,
        "rag_mode": rag_mode,
        **rag_fields,
        **tool_fields,
    }


def write_baseline_csv(rows: List[Dict[str, Any]], path: str | Path) -> None:
    """Escreve as linhas no CSV com as colunas do baseline (ordem fixa)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    log.info(f"  💾 CSV de métricas (baseline) salvo em: {p}  ({len(rows)} linha(s))")


def export_baseline_csv(
    pairs: List[tuple], path: str | Path
) -> List[Dict[str, Any]]:
    """Gera e escreve o CSV a partir de pares (result, snapshot). Retorna as linhas."""
    rows: List[Dict[str, Any]] = []
    for result, snapshot in pairs:
        try:
            rows.append(compute_row(result or {}, snapshot or {}))
        except Exception as exc:
            log.warning(f"  ⚠️  Falha ao computar métricas de baseline p/ um result: {exc}")
    write_baseline_csv(rows, path)
    return rows

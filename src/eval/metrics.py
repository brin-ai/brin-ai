"""
Métricas estatísticas para avaliação de agentes de IA.

Referências:
  pass@k  — "Evaluating Large Language Models Trained on Code"
            Chen et al., NeurIPS 2021
            https://proceedings.neurips.cc/paper/2019/file/7298332f04ac004a0ca44cc69ecf6f6b-Paper.pdf

  pass^k  — "τ-Bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains"
            Yao et al., 2024
            https://arxiv.org/abs/2406.12045

  Discussão — "Demystifying Evals for AI Agents"
             Anthropic Engineering, 2025
             https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents
"""

from __future__ import annotations

from math import comb
from typing import Dict, List

from src.eval.task import TaskResult


# ─────────────────────────────────────────────────────────────────────────────
# pass@k  (estimador não-viesado)
# ─────────────────────────────────────────────────────────────────────────────

def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Estimador não-viesado de pass@k.

    Mede a probabilidade de que pelo menos uma de k tentativas seja
    bem-sucedida. Útil para agentes de geração de código onde qualquer
    solução correta conta.

    Fórmula (Chen et al., 2021):
        pass@k = 1 - C(n - c, k) / C(n, k)

    Args:
        n: número total de trials executadas
        c: número de trials bem-sucedidas
        k: número de trials amostradas (k ≤ n)

    Returns:
        Probabilidade estimada de pass@k ∈ [0.0, 1.0]
    """
    if k > n:
        raise ValueError(f"k ({k}) não pode ser maior que n ({n})")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


# ─────────────────────────────────────────────────────────────────────────────
# pass^k  (consistência — todas as k trials devem passar)
# ─────────────────────────────────────────────────────────────────────────────

def pass_k_all(n: int, c: int, k: int) -> float:
    """
    Probabilidade de que TODAS as k trials sejam bem-sucedidas.

    Mede consistência: agentes com pass^k alto entregam comportamento
    confiável em todas as execuções. Crítico para agentes voltados ao usuário.

    Referência: τ-Bench (Yao et al., 2024)
    Aproximação: p^k  onde p = c/n

    Args:
        n: número total de trials executadas
        c: número de trials bem-sucedidas
        k: número de trials consideradas

    Returns:
        Probabilidade estimada de pass^k ∈ [0.0, 1.0]
    """
    if n == 0:
        return 0.0
    p = c / n
    return p ** k


# ─────────────────────────────────────────────────────────────────────────────
# Métricas agregadas de suite
# ─────────────────────────────────────────────────────────────────────────────

def compute_task_metrics(result: TaskResult, max_k: int = 5) -> TaskResult:
    """
    Calcula pass@k e pass^k para todos os valores de k até min(max_k, n_trials).

    Também agrega scores médios por grader.

    Args:
        result: TaskResult com trials já preenchidas
        max_k:  k máximo a computar (default 5)

    Returns:
        O mesmo TaskResult com pass_at e pass_k_all preenchidos
    """
    n = result.n_trials
    c = result.n_successes

    for k in range(1, min(max_k, n) + 1):
        result.pass_at[k]    = pass_at_k(n, c, k)
        result.pass_k_all[k] = pass_k_all(n, c, k)

    # Média de scores por grader
    grader_acc: Dict[str, List[float]] = {}
    for trial in result.trials:
        for grader_name, gr in trial.grader_results.items():
            if gr.error is None:
                grader_acc.setdefault(grader_name, []).append(gr.score)

    result.grader_scores = {
        name: sum(scores) / len(scores)
        for name, scores in grader_acc.items()
        if scores
    }

    return result


def aggregate_suite_metrics(task_results: List[TaskResult]) -> Dict:
    """
    Agrega métricas de uma suite completa de tasks.

    Returns dict com:
        - n_tasks: total de tasks
        - n_trials_total: total de trials
        - success_rate: taxa de sucesso global (pass@1)
        - pass_at: dict k -> média de pass@k sobre todas as tasks
        - pass_k_all: dict k -> média de pass^k sobre todas as tasks
        - by_language: breakdown por linguagem
        - by_grader: média de score por grader
        - avg_attempts: média de tentativas nas trials bem-sucedidas
        - avg_elapsed_s: tempo médio por trial
    """
    if not task_results:
        return {}

    # Coletar todas as métricas
    all_pass_at:   Dict[int, List[float]] = {}
    all_pass_k_all: Dict[int, List[float]] = {}
    by_language:   Dict[str, Dict] = {}
    by_grader:     Dict[str, List[float]] = {}

    total_trials   = 0
    total_success  = 0
    total_attempts: List[float] = []
    total_elapsed:  List[float] = []

    for tr in task_results:
        lang = tr.task.language
        total_trials   += tr.n_trials
        total_success  += tr.n_successes

        # Tentativas e tempo das trials bem-sucedidas
        for trial in tr.trials:
            if trial.passed:
                total_attempts.append(trial.transcript.attempts)
            total_elapsed.append(trial.transcript.elapsed_s)

        # pass@k por task
        for k, v in tr.pass_at.items():
            all_pass_at.setdefault(k, []).append(v)
        for k, v in tr.pass_k_all.items():
            all_pass_k_all.setdefault(k, []).append(v)

        # Por linguagem
        lang_bucket = by_language.setdefault(lang, {
            "n_tasks": 0, "n_success": 0, "success_rate": 0.0,
        })
        lang_bucket["n_tasks"] += 1
        if tr.n_successes > 0:
            lang_bucket["n_success"] += 1

        # Por grader
        for gname, gscore in tr.grader_scores.items():
            by_grader.setdefault(gname, []).append(gscore)

    # Finaliza breakdown por linguagem
    for lang, bucket in by_language.items():
        n = bucket["n_tasks"]
        bucket["success_rate"] = bucket["n_success"] / n if n else 0.0

    return {
        "n_tasks":       len(task_results),
        "n_trials_total": total_trials,
        "success_rate":  total_success / total_trials if total_trials else 0.0,
        "pass_at": {
            k: sum(vals) / len(vals)
            for k, vals in all_pass_at.items()
        },
        "pass_k_all": {
            k: sum(vals) / len(vals)
            for k, vals in all_pass_k_all.items()
        },
        "by_language": by_language,
        "by_grader": {
            name: sum(scores) / len(scores)
            for name, scores in by_grader.items()
        },
        "avg_attempts":  (sum(total_attempts) / len(total_attempts)) if total_attempts else 0.0,
        "avg_elapsed_s": (sum(total_elapsed) / len(total_elapsed)) if total_elapsed else 0.0,
    }

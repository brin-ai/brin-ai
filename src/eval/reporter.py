"""
EvalReporter — relatório formatado dos resultados de avaliação BrinAI.

Gera dois formatos:
  1. Console  : Rich-formatted com tabelas, barras de progresso e breakdown
  2. JSON     : Arquivo estruturado para análise posterior e CI/CD

O relatório inclui:
  - Métricas globais (pass@k, pass^k, success rate)
  - Breakdown por linguagem e por grader
  - Tabela de tasks (por task: trials, sucesso, scores, tentativas)
  - Listagem de falhas com detalhes para debugging
  - Recomendações baseadas nos resultados (saturation, capability gaps)

Referência: "Demystifying Evals for AI Agents" — Anthropic Engineering, 2025
  "Check the transcripts. You won't know if your graders are working well
   unless you read the transcripts and grades from many trials."
  "Monitor for capability eval saturation."
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    from rich import box
    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False

from src.eval.harness import SuiteResult
from src.eval.task import TaskResult, Trial


_console = Console() if _RICH_AVAILABLE else None


# ─────────────────────────────────────────────────────────────────────────────
# Helpers de formatação
# ─────────────────────────────────────────────────────────────────────────────

def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _bar(score: float, width: int = 10) -> str:
    filled = int(score * width)
    return "█" * filled + "░" * (width - filled)


def _pass_icon(passed: bool) -> str:
    return "✅" if passed else "❌"


def _score_color(score: float) -> str:
    """Retorna cor Rich baseada no score."""
    if score >= 0.8:
        return "green"
    elif score >= 0.6:
        return "yellow"
    else:
        return "red"


# ─────────────────────────────────────────────────────────────────────────────
# EvalReporter
# ─────────────────────────────────────────────────────────────────────────────

class EvalReporter:
    """
    Gera relatórios de avaliação para o console (Rich) e em JSON.

    Fiel à metodologia da literatura:
      - Distingue capability vs. regression suites
      - Alerta sobre saturação de eval
      - Destaca tarefas que precisam de revisão (transcripts a ler!)
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    # ── API pública ───────────────────────────────────────────────────────────

    def print_report(self, result: SuiteResult) -> None:
        """Imprime relatório completo no console."""
        if _RICH_AVAILABLE:
            self._rich_report(result)
        else:
            self._plain_report(result)

    def save_json(self, result: SuiteResult, path: str | Path) -> None:
        """Salva resultado completo em JSON."""
        data = self._to_dict(result)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        if self.verbose:
            print(f"  💾 Relatório JSON salvo em: {p}")

    # ── Rich report ───────────────────────────────────────────────────────────

    def _rich_report(self, result: SuiteResult) -> None:
        c   = _console
        agg = result.aggregate

        # ── Cabeçalho ─────────────────────────────────────────────────────
        suite_type_icon = "🔬" if result.suite_type == "capability" else "🛡️"
        c.print()
        c.print(Panel(
            f"[bold cyan]BrinAI Evaluation Report[/bold cyan]\n"
            f"Suite: [bold]{result.suite_name}[/bold]  "
            f"{suite_type_icon} [{result.suite_type}]\n"
            f"Iniciado: {result.started_at[:19]}  "
            f"Finalizado: {(result.finished_at or '')[:19]}",
            border_style="cyan",
        ))

        # ── Métricas globais ───────────────────────────────────────────────
        sr = agg.get("success_rate", 0.0)
        c.print(f"\n[bold]📊 Métricas Globais[/bold]")
        c.print(f"  Tasks:          {agg.get('n_tasks', 0)}")
        c.print(f"  Trials totais:  {agg.get('n_trials_total', 0)}")
        color = _score_color(sr)
        c.print(f"  Success rate:   [{color}]{_pct(sr)}[/{color}]  [{_bar(sr)}]")

        # pass@k e pass^k
        pass_at   = agg.get("pass_at", {})
        pass_k    = agg.get("pass_k_all", {})
        if pass_at:
            c.print()
            c.print(f"  [bold]pass@k[/bold] (ao menos 1 em k trials — Chen et al., 2021):")
            for k, v in sorted(pass_at.items()):
                col = _score_color(v)
                c.print(f"    k={k}: [{col}]{_pct(v)}[/{col}]  [{_bar(v)}]")
        if pass_k:
            c.print()
            c.print(f"  [bold]pass^k[/bold] (todas as k trials — τ-Bench, Yao et al., 2024):")
            for k, v in sorted(pass_k.items()):
                col = _score_color(v)
                c.print(f"    k={k}: [{col}]{_pct(v)}[/{col}]  [{_bar(v)}]")

        # ── Por linguagem ──────────────────────────────────────────────────
        by_lang = agg.get("by_language", {})
        if by_lang:
            c.print(f"\n[bold]🌐 Por Linguagem[/bold]")
            lang_table = Table(box=box.SIMPLE)
            lang_table.add_column("Linguagem")
            lang_table.add_column("Tasks", justify="right")
            lang_table.add_column("Sucesso", justify="right")
            lang_table.add_column("Taxa", justify="right")
            lang_table.add_column("Barra")
            for lang, stats in sorted(by_lang.items()):
                rate  = stats["success_rate"]
                color = _score_color(rate)
                lang_table.add_row(
                    lang,
                    str(stats["n_tasks"]),
                    str(stats["n_success"]),
                    f"[{color}]{_pct(rate)}[/{color}]",
                    _bar(rate),
                )
            c.print(lang_table)

        # ── Por grader ─────────────────────────────────────────────────────
        by_grader = agg.get("by_grader", {})
        if by_grader:
            c.print(f"\n[bold]🎯 Por Grader[/bold]")
            grader_table = Table(box=box.SIMPLE)
            grader_table.add_column("Grader")
            grader_table.add_column("Tipo")
            grader_table.add_column("Score Médio", justify="right")
            grader_table.add_column("Barra")
            for gname, gscore in sorted(by_grader.items()):
                color = _score_color(gscore)
                gtype = self._get_grader_type(gname)
                grader_table.add_row(
                    gname,
                    gtype,
                    f"[{color}]{_pct(gscore)}[/{color}]",
                    _bar(gscore),
                )
            c.print(grader_table)

        # ── Tabela de tasks ────────────────────────────────────────────────
        c.print(f"\n[bold]📋 Resultado por Task[/bold]")
        task_table = Table(box=box.SIMPLE, show_header=True)
        task_table.add_column("Task", max_width=40)
        task_table.add_column("Lang")
        task_table.add_column("Pass")
        task_table.add_column("Trials", justify="right")
        task_table.add_column("Tentativas", justify="right")
        task_table.add_column("Scores")

        for tr in result.task_results:
            ok = tr.n_successes > 0
            scores_str = "  ".join(
                f"{n}={_pct(s)}" for n, s in sorted(tr.grader_scores.items())
            )
            task_table.add_row(
                tr.task.id[:40],
                tr.task.language,
                "✅" if ok else "❌",
                f"{tr.n_successes}/{tr.n_trials}",
                f"{tr.avg_attempts:.1f}",
                scores_str or "—",
            )

        c.print(task_table)

        # ── Falhas para revisão ────────────────────────────────────────────
        failures = [tr for tr in result.task_results if tr.n_successes == 0]
        if failures:
            c.print(f"\n[bold red]❌ Tasks que falharam em todas as trials ({len(failures)})[/bold red]")
            c.print(
                "[dim]→ Leia os transcripts para entender se foi falha real do agente "
                "ou problema no grader / especificação da task.[/dim]"
            )
            for tr in failures[:10]:
                last_trial = tr.trials[-1] if tr.trials else None
                error_msg  = ""
                if last_trial:
                    error_msg = (
                        last_trial.transcript.pipeline_result.get("error", "")
                        or ""
                    )[:80]
                c.print(f"  • [bold]{tr.task.id[:50]}[/bold]")
                if error_msg:
                    c.print(f"    [dim]{error_msg}[/dim]")

        # ── Alertas de saturação ──────────────────────────────────────────
        self._print_saturation_alerts(result, c)

    def _print_saturation_alerts(self, result: SuiteResult, c: Any) -> None:
        """
        Alerta sobre saturação de eval e gaps de capability.

        "Eval saturation occurs when an agent passes all the solvable tasks,
         leaving no room for improvement." — Anthropic Engineering
        """
        agg = result.aggregate
        sr  = agg.get("success_rate", 0.0)

        c.print()
        if sr >= 0.95 and result.suite_type == "capability":
            c.print(Panel(
                "⚠️  [bold yellow]ALERTA DE SATURAÇÃO[/bold yellow]\n\n"
                "A capability suite atingiu ≥ 95% de sucesso.\n"
                "Considere:\n"
                "  1. Graduar esta suite para [bold]regression[/bold] (testa consistência)\n"
                "  2. Criar tasks mais difíceis para uma nova capability suite\n"
                "  3. 'Eval saturation: a 100% eval tracks regressions but provides\n"
                "      no signal for improvement.' — Anthropic Engineering",
                border_style="yellow",
            ))
        elif sr <= 0.1 and result.suite_type == "regression":
            c.print(Panel(
                "🚨 [bold red]ALERTA DE REGRESSÃO[/bold red]\n\n"
                f"A regression suite caiu para {_pct(sr)}!\n"
                "Verifique imediatamente:\n"
                "  1. Mudanças recentes no modelo ou prompts\n"
                "  2. Problemas na infraestrutura Docker\n"
                "  3. Bugs introduzidos nos agentes\n"
                "  Leia os transcripts das trials que falharam.",
                border_style="red",
            ))

    # ── Relatório plain text (fallback sem Rich) ──────────────────────────────

    def _plain_report(self, result: SuiteResult) -> None:
        agg = result.aggregate
        print(f"\n{'═'*70}")
        print(f"📊 BrinAI Evaluation Report — {result.suite_name!r}")
        print(f"{'═'*70}")
        print(f"  Tasks:         {agg.get('n_tasks', 0)}")
        print(f"  Trials:        {agg.get('n_trials_total', 0)}")
        print(f"  Success rate:  {_pct(agg.get('success_rate', 0.0))}")

        for k, v in sorted(agg.get("pass_at", {}).items()):
            print(f"  pass@{k}:       {_pct(v)}")
        for k, v in sorted(agg.get("pass_k_all", {}).items()):
            print(f"  pass^{k}:       {_pct(v)}")

        print(f"\n  Por grader:")
        for g, s in sorted(agg.get("by_grader", {}).items()):
            print(f"    {g:<20}  {_pct(s)}")

        print(f"\n  Por linguagem:")
        for lang, stats in sorted(agg.get("by_language", {}).items()):
            print(f"    {lang:<12}  {_pct(stats['success_rate'])}  ({stats['n_success']}/{stats['n_tasks']})")

        print(f"{'═'*70}\n")

    # ── Serialização JSON ─────────────────────────────────────────────────────

    def _to_dict(self, result: SuiteResult) -> Dict:
        return {
            "suite_name":   result.suite_name,
            "suite_type":   result.suite_type,
            "started_at":   result.started_at,
            "finished_at":  result.finished_at,
            "n_trials":     result.n_trials,
            "harness_meta": result.harness_meta,
            "aggregate":    result.aggregate,
            "task_results": [
                self._task_result_to_dict(tr) for tr in result.task_results
            ],
        }

    def _task_result_to_dict(self, tr: TaskResult) -> Dict:
        return {
            "task_id":        tr.task.id,
            "language":       tr.task.language,
            "repository":     tr.task.repository,
            "scenario_name":  tr.task.scenario_name,
            "suite_type":     tr.task.suite_type,
            "n_trials":       tr.n_trials,
            "n_successes":    tr.n_successes,
            "success_rate":   tr.success_rate,
            "avg_attempts":   tr.avg_attempts,
            "avg_elapsed_s":  tr.avg_elapsed_s,
            "pass_at":        tr.pass_at,
            "pass_k_all":     tr.pass_k_all,
            "grader_scores":  tr.grader_scores,
            "trials": [self._trial_to_dict(t) for t in tr.trials],
        }

    def _trial_to_dict(self, trial: Trial) -> Dict:
        return {
            "trial_num":      trial.trial_num,
            "passed":         trial.passed,
            "composite_score": trial.composite_score,
            "attempts":       trial.transcript.attempts,
            "elapsed_s":      trial.transcript.elapsed_s,
            "started_at":     trial.started_at,
            "finished_at":    trial.finished_at,
            "grader_results": {
                name: {
                    "score":      gr.score,
                    "passed":     gr.passed,
                    "grader_type": gr.grader_type,
                    "error":      gr.error,
                    "assertions": [
                        {"name": a.name, "passed": a.passed, "score": a.score, "detail": a.detail}
                        for a in gr.assertions
                    ],
                    "details":    gr.details,
                }
                for name, gr in trial.grader_results.items()
            },
            "cucumber_metrics": trial.transcript.cucumber_metrics,
            "run_id": trial.transcript.pipeline_result.get("run_id"),
            "model_name": trial.transcript.pipeline_result.get("model_name"),
            "provider": trial.transcript.pipeline_result.get("provider"),
            "replay": trial.transcript.pipeline_result.get("replay"),
            "planning_prompt_artifacts": trial.transcript.pipeline_result.get("planning_prompt_artifacts") or [],
            "planning_stage": trial.transcript.pipeline_result.get("planning_stage"),
            "attempts_log": trial.transcript.pipeline_result.get("attempts_log") or [],
            "trace": trial.transcript.pipeline_result.get("trace"),
            "error": trial.transcript.pipeline_result.get("error"),
        }

    # ── Utilitários ───────────────────────────────────────────────────────────

    @staticmethod
    def _get_grader_type(name: str) -> str:
        type_map = {
            "cucumber":      "code",
            "step_coverage": "code",
            "efficiency":    "code",
            "code_quality":  "model",
        }
        return type_map.get(name, "code")

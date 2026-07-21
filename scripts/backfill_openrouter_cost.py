"""Backfill do CUSTO real do OpenRouter, PÓS-run, a partir dos generation_id salvos.

Por que existe: o OpenRouter só devolve `usage.cost` na própria resposta quando o
"usage accounting" está ligado; e o endpoint `/generation?id=...` costuma dar 404 no
instante logo após a chamada (delay de propagação). Rodando DEPOIS do run, as gerações
já estão indexadas, então buscamos o custo real por `generation_id` (mesmo mecanismo do
`fetch_openrouter_generation_usage`) e recompomos llm_cost + baseline_metrics + summary.

Não toca no pipeline nem no langchain. Exige OPENROUTER_API_KEY no ambiente.

Uso:
  OPENROUTER_API_KEY=... python scripts/backfill_openrouter_cost.py output/agents_results.json
  python scripts/backfill_openrouter_cost.py output/agents_results.json --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.core.llm_costs import (
    aggregate_pipeline_costs,
    fetch_openrouter_generation_usage,
    merge_usage_metadata,
    summarize_pipeline_cost,
    usage_to_cost_block,
)
from src.eval.baseline_metrics import compute_row, write_baseline_csv


def _iter_artifacts(result):
    for a in result.get("planning_prompt_artifacts") or []:
        if isinstance(a, dict):
            yield a
    for att in result.get("attempts_log") or []:
        if not isinstance(att, dict):
            continue
        for a in att.get("prompt_artifacts") or []:
            if isinstance(a, dict):
                yield a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="Caminho do agents_results.json")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="Só reporta quantos custos faltam; não busca nem grava")
    args = ap.parse_args()

    if not args.dry_run and not os.getenv("OPENROUTER_API_KEY"):
        print("ERRO: defina OPENROUTER_API_KEY para buscar o custo real.", file=sys.stderr)
        sys.exit(2)

    with open(args.results, encoding="utf-8") as f:
        data = json.load(f)

    # cache por generation_id (o mesmo id pode aparecer em mais de um artifact)
    cost_cache: dict[str, dict] = {}
    n_missing = n_filled = n_still_missing = 0

    for result in data:
        for art in _iter_artifacts(result):
            usage = art.get("llm_usage") or {}
            gid = usage.get("generation_id")
            if not gid or usage.get("cost_available"):
                continue
            n_missing += 1
            if args.dry_run:
                continue
            if gid not in cost_cache:
                cost_cache[gid] = fetch_openrouter_generation_usage(
                    gid, base_url=args.base_url, retries=args.retries
                )
            lookup = cost_cache[gid]
            if lookup.get("cost_available"):
                merged = merge_usage_metadata(usage, lookup)
                art["llm_usage"] = merged
                art["cost"] = usage_to_cost_block(merged)
                art.setdefault("response_metadata", {})["llm_usage"] = merged
                art["response_metadata"]["cost"] = art["cost"]
                n_filled += 1
            else:
                n_still_missing += 1

    if args.dry_run:
        print(f"[dry-run] artifacts com generation_id e SEM custo: {n_missing}")
        return

    # Recompõe custo consolidado + baseline por result, e o summary agregado.
    for result in data:
        result["llm_cost"] = summarize_pipeline_cost(result)
        try:
            result["baseline_metrics"] = compute_row(result, result.get("_eval_inputs") or {})
        except Exception as exc:  # pragma: no cover - defensivo
            print(f"  aviso: baseline_metrics falhou p/ um result: {exc}", file=sys.stderr)

    with open(args.results, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)

    rows = [r["baseline_metrics"] for r in data if isinstance(r.get("baseline_metrics"), dict)]
    if rows:
        write_baseline_csv(rows, os.path.splitext(args.results)[0] + "_metrics.csv")

    summary_path = os.path.splitext(args.results)[0] + "_summary.json"
    if os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        summary["llm_cost"] = aggregate_pipeline_costs(data)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)

    print(f"Backfill: {n_filled} custo(s) preenchido(s); {n_still_missing} ainda sem custo "
          f"(de {n_missing} faltando). JSON/CSV/summary atualizados.")


if __name__ == "__main__":
    main()

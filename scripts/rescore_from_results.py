"""Recomputa as métricas de baseline (baseline_metrics.compute_row) a partir de um
`agents_results.json` JÁ EXISTENTE, SEM re-executar o pipeline (sem custo de LLM/Docker).

Requer que os results tenham `_eval_inputs` (ground truth persistido pelo main.py:
feature_content + step_definition_matches + snapshot_step_definition_file +
step_definitions_files). Assim dá para iterar no CÁLCULO das métricas
(repro_*/score_*/eval_*/execution_error/custo) e regenerar CSV/JSON em segundos.

Uso:
  python scripts/rescore_from_results.py output/agents_results.json
  python scripts/rescore_from_results.py output/agents_results.json --csv out.csv --write-json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.eval.baseline_metrics import compute_row, write_baseline_csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="Caminho do agents_results.json")
    ap.add_argument("--csv", default=None, help="Saída CSV (default: <results>_metrics.csv)")
    ap.add_argument("--write-json", action="store_true",
                    help="Regrava o JSON de entrada com baseline_metrics atualizado")
    args = ap.parse_args()

    with open(args.results, encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    missing_inputs = 0
    for res in data:
        snap = res.get("_eval_inputs")
        if not snap:
            missing_inputs += 1
            snap = {}  # compute_row degrada com o que houver no próprio result
        row = compute_row(res, snap)
        res["baseline_metrics"] = row
        rows.append(row)

    csv_path = args.csv or (os.path.splitext(args.results)[0] + "_metrics.csv")
    write_baseline_csv(rows, csv_path)

    if args.write_json:
        with open(args.results, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

    note = f"  ({missing_inputs} sem _eval_inputs — rode main.py novamente para tê-los)" if missing_inputs else ""
    print(f"Rescored {len(rows)} linha(s) -> {csv_path}{note}")


if __name__ == "__main__":
    main()

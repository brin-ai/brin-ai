"""
BrinAI Evaluation Runner — CLI para execução do sistema de avaliação.

Executa o harness de avaliação sobre uma suite de tasks, aplicando os três
tipos de graders e calculando métricas pass@k e pass^k.

Uso:
  python src/eval_runner.py data/sample.jsonl
  python src/eval_runner.py data/sample.jsonl --trials 3 --output output/eval_result.json
  python src/eval_runner.py data/sample.jsonl --suite-type regression --no-llm-grader
  python src/eval_runner.py data/sample.jsonl --filter-lang nodejs --max-tasks 20

Referência: "Demystifying Evals for AI Agents" — Anthropic Engineering, 2025
  "Start early and don't wait for the perfect suite."
  "Source realistic tasks from the failures you see."
  "Design graders thoughtfully and combine multiple types."
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Garante que o diretório raiz está no path
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.agents.correction_agent import CorrectionAgent
from src.agents.planning_agent import PlanningAgent
from src.agents.unified_steps_agent import UnifiedStepsAgent
from src.core.model_config import (
    ModelConfig,
    create_llm,
    get_valid_coder_families,
    infer_provider_from_model_name,
    resolve_model_selection,
)
from src.core.pipeline import Pipeline
from src.eval.graders.cucumber import CucumberGrader
from src.eval.graders.coverage import StepCoverageGrader
from src.eval.graders.efficiency import EfficiencyGrader
from src.eval.graders.quality import CodeQualityGrader
from src.eval.harness import EvaluationHarness
from src.eval.reporter import EvalReporter
from src.eval.suite import EvalSuite
from src.utils.logger import log, setup_logger


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "BrinAI Eval Runner — avalia o agente de geração de step definitions\n"
            "usando harness multi-grader com métricas pass@k e pass^k.\n\n"
            "Baseado em: Anthropic Engineering — 'Demystifying Evals for AI Agents'"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Dataset
    parser.add_argument(
        "dataset",
        help="Arquivo .jsonl ou .json com snapshots (tasks de avaliação)",
    )

    # Suite
    parser.add_argument(
        "--suite-type", "-t",
        choices=["capability", "regression"],
        default="capability",
        help=(
            "Tipo da suite: 'capability' (mede o que o agente consegue fazer, "
            "pass rate baixo esperado) | 'regression' (garante que nada regrediu, "
            "≈ 100%% pass rate esperado). Default: capability"
        ),
    )
    parser.add_argument(
        "--suite-name", "-n",
        default=None,
        help="Nome da suite (default: nome do arquivo dataset)",
    )

    # Trials
    parser.add_argument(
        "--trials", "-k",
        type=int,
        default=1,
        help=(
            "Número de trials por task (k). Múltiplas trials permitem calcular "
            "pass@k e pass^k. Aumenta o tempo de execução proporcionalmente. "
            "Default: 1"
        ),
    )

    # Filtros
    parser.add_argument("--filter-lang",  default=None, help="Filtra por linguagem (nodejs | java | ruby)")
    parser.add_argument("--filter-repo",  default=None, help="Filtra por substring no nome do repositório")
    parser.add_argument("--max-tasks",    type=int, default=None, help="Limita o número de tasks")

    # Graders
    parser.add_argument(
        "--no-llm-grader",
        action="store_true",
        help="Desativa CodeQualityGrader (LLM). Útil quando você não quiser consumir chamadas do modelo.",
    )
    parser.add_argument(
        "--no-coverage-grader",
        action="store_true",
        help="Desativa StepCoverageGrader.",
    )

    # Modelo
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument("--model", "-m", default=None, help="Modelo específico a avaliar")
    model_group.add_argument(
        "--model-size",
        choices=["small", "medium", "large", "all"],
        default=None,
        help="Categoria de tamanho registrada para avaliação",
    )
    model_group.add_argument(
        "--model-family",
        action="append",
        default=None,
        help="Família registrada de modelos, ex: qwen2.5-coder; pode repetir a flag",
    )
    model_group.add_argument(
        "--benchmark-valid-coder-families",
        action="store_true",
        help="Avalia todas as famílias coder válidas registradas",
    )
    parser.add_argument(
        "--family-tier",
        choices=["small", "medium", "large", "all"],
        default="all",
        help="Faixa usada com --model-family ou benchmark de famílias",
    )
    parser.add_argument(
        "--openrouter-url",
        default="https://openrouter.ai/api/v1",
        help="Base URL da API OpenRouter",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434", help=argparse.SUPPRESS)
    parser.add_argument("--eval-model",        default=None,
                        help="Modelo para o CodeQualityGrader (default: mesmo que --model)")

    # Pipeline
    parser.add_argument("--max-attempts",      type=int, default=4)
    parser.add_argument("--generation-samples", type=int, default=1,
                        help="Best-of-N na geração: nº de amostras (MESMO modelo) "
                             "selecionadas pelo gate. 1 = single-shot (default).")
    parser.add_argument("--timeout",           type=int, default=600)
    parser.add_argument("--dry-run",           action="store_true",
                        help="Não executa Docker (apenas testa o pipeline e graders)")
    parser.add_argument("--max-workers",       type=int, default=1,
                        help="Paralelismo entre tasks (use 1 com Docker compartilhado)")

    # Output
    parser.add_argument("--output",  "-o",  default=None,
                        help="Arquivo JSON de saída (default: output/eval_<timestamp>.json)")
    parser.add_argument("--log",     "-l",  default=None,
                        help="Arquivo de log (default: logs/eval_<timestamp>.txt)")
    parser.add_argument("--quiet",   "-q",  action="store_true",
                        help="Suprime logs detalhados do pipeline")

    args = parser.parse_args()

    # ── Setup de output ────────────────────────────────────────────────────
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path   = args.log    or f"logs/eval_{timestamp}.txt"
    output_path = args.output or f"output/eval_{timestamp}.json"

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    setup_logger(log_path)

    # ── Banner ─────────────────────────────────────────────────────────────
    log.info(f"{'═'*70}")
    log.info(f"🧪  BrinAI — Evaluation Runner")
    log.info(f"{'═'*70}")
    log.info(f"  Dataset      : {args.dataset}")
    log.info(f"  Suite type   : {args.suite_type}")
    log.info(f"  Trials / task: {args.trials}")
    requested_model_label = (
        args.model
        or (",".join(args.model_family) if args.model_family else None)
        or args.model_size
        or ("valid-coder-families" if args.benchmark_valid_coder_families else None)
        or "default"
    )
    log.info(f"  Modelo       : {requested_model_label}")
    log.info(f"  Saída JSON   : {output_path}")
    log.info(f"  Log          : {log_path}")
    if args.dry_run:
        log.info(f"  Modo         : DRY-RUN (sem Docker)")
    log.info(f"{'═'*70}")

    # ── Carrega suite ──────────────────────────────────────────────────────
    log.info(f"\n📦 Carregando suite de avaliação...")
    suite = EvalSuite.from_jsonl(
        path             = args.dataset,
        suite_name       = args.suite_name or Path(args.dataset).stem,
        suite_type       = args.suite_type,
        filter_language  = args.filter_lang,
        filter_repo      = args.filter_repo,
        max_tasks        = args.max_tasks,
    )
    log.info(f"  ✅ {suite}")

    if len(suite) == 0:
        log.error("  ❌ Suite vazia após filtros. Verifique os parâmetros.")
        sys.exit(1)

    try:
        model_configs = resolve_model_selection(
            model_name=args.model,
            model_size=args.model_size,
            model_family=args.model_family,
            benchmark_valid_coder_families=args.benchmark_valid_coder_families,
            family_tier=args.family_tier,
            ollama_url=args.ollama_url,
        )
    except ValueError as e:
        parser.error(str(e))

    log.info(f"\n🤖 Inicializando avaliação para {len(model_configs)} modelo(s)...")
    if args.model_family:
        log.info(f"  🧬 Família(s): {', '.join(args.model_family)} | faixa={args.family_tier}")
    elif args.benchmark_valid_coder_families:
        valid_families = ", ".join(sorted(get_valid_coder_families().keys()))
        log.info(f"  🧬 Benchmark famílias coder válidas: {valid_families} | faixa={args.family_tier}")

    reporter = EvalReporter(verbose=True)
    run_results = []

    for i_model, model_config in enumerate(model_configs, 1):
        log.info(f"\n{'═'*80}")
        log.info(f"🚀 AVALIANDO MODELO {i_model}/{len(model_configs)}: {model_config.model_name}")
        log.info(f"   Provider: {model_config.provider} | Family: {model_config.family} | Tier: {model_config.size_tier}")
        log.info(f"{'═'*80}")

        llm = create_llm(
            model_config,
            ollama_url=args.ollama_url,
            openrouter_url=args.openrouter_url,
            request_timeout=args.timeout,
        )
        pipeline = Pipeline(
            planning_agent=PlanningAgent(llm, timeout_seconds=args.timeout),
            generation_agent=UnifiedStepsAgent(llm, timeout_seconds=args.timeout),
            correction_agent=CorrectionAgent(llm, timeout_seconds=args.timeout),
            llm=llm,
            max_attempts=args.max_attempts,
            docker_timeout=args.timeout,
            llm_timeout=args.timeout,
            dry_run=args.dry_run,
            generation_samples=args.generation_samples,
        )
        pipeline.set_execution_context(
            model_name=model_config.model_name,
            provider=model_config.provider,
            run_id=f"eval-{timestamp}-{i_model:02d}",
            rag_enabled=False,
        )

        # ── Configura graders ──────────────────────────────────────────────
        log.info(f"\n🎯 Configurando graders...")
        graders = [CucumberGrader()]
        log.info(f"  + CucumberGrader [code]")

        if not args.no_coverage_grader:
            graders.append(StepCoverageGrader())
            log.info(f"  + StepCoverageGrader [code]")

        graders.append(EfficiencyGrader(max_attempts=args.max_attempts))
        log.info(f"  + EfficiencyGrader [code]")

        if not args.no_llm_grader:
            eval_model_name = args.eval_model or model_config.model_name
            if eval_model_name == model_config.model_name:
                eval_llm = llm
            else:
                eval_llm = create_llm(
                    ModelConfig(
                        model_name=eval_model_name,
                        provider=infer_provider_from_model_name(eval_model_name),
                        temperature=0.0,
                    ),
                    ollama_url=args.ollama_url,
                    openrouter_url=args.openrouter_url,
                    request_timeout=args.timeout,
                )
            graders.append(CodeQualityGrader(llm=eval_llm))
            log.info(f"  + CodeQualityGrader [model] ({eval_model_name})")
        else:
            log.info(f"  - CodeQualityGrader [DESATIVADO]")

        harness = EvaluationHarness(
            pipeline=pipeline,
            graders=graders,
            max_workers=args.max_workers,
            verbose=not args.quiet,
        )

        log.info(f"\n🚀 Iniciando avaliação ({len(suite)} tasks × {args.trials} trials)...\n")
        result = harness.run_suite(suite, n_trials=args.trials)
        result.harness_meta["model_config"] = {
            "model_name": model_config.model_name,
            "provider": model_config.provider,
            "family": model_config.family,
            "specialization": model_config.specialization,
            "size_tier": model_config.size_tier,
            "capabilities": model_config.capabilities.to_dict(),
        }
        result.harness_meta["replay"] = {
            "dataset_path": str(Path(args.dataset).resolve()),
            "suite_name": suite.name,
            "suite_type": suite.suite_type,
            "trials": args.trials,
            "max_attempts": args.max_attempts,
            "docker_timeout": args.timeout,
            "max_workers": args.max_workers,
            "log_path": str(Path(log_path).resolve()),
            "output_path": str(Path(output_path).resolve()),
            "run_id_prefix": f"eval-{timestamp}-{i_model:02d}",
        }
        reporter.print_report(result)
        run_results.append((model_config, result))

    # ── Relatório e salvamento ─────────────────────────────────────────────
    if len(run_results) == 1:
        reporter.save_json(run_results[0][1], output_path)
    else:
        combined_data = {
            "suite_name": suite.name,
            "suite_type": suite.suite_type,
            "started_at": run_results[0][1].started_at if run_results else None,
            "finished_at": datetime.now().isoformat(),
            "n_runs": len(run_results),
            "runs": [],
            "summary": {
                "models": [],
            },
        }
        for model_config, result in run_results:
            result_dict = reporter._to_dict(result)
            result_dict["model_config"] = result.harness_meta.get("model_config", {})
            combined_data["runs"].append(result_dict)
            combined_data["summary"]["models"].append({
                "model_name": model_config.model_name,
                "family": model_config.family,
                "size_tier": model_config.size_tier,
                "provider": model_config.provider,
                "success_rate": result.aggregate.get("success_rate", 0.0),
                "n_tasks": result.aggregate.get("n_tasks", 0),
            })

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(combined_data, f, indent=2, ensure_ascii=False)
        log.info(f"  💾 Relatório JSON combinado salvo em: {output_path}")

    log.info(f"\n  📝 Log salvo em : {log_path}")
    log.info(f"  💾 JSON salvo em: {output_path}")

    # ── Exit code ──────────────────────────────────────────────────────────
    if args.suite_type == "regression":
        below_threshold = [
            (model_config.model_name, result.aggregate.get("success_rate", 0.0))
            for model_config, result in run_results
            if result.aggregate.get("success_rate", 0.0) < 0.80
        ]
        if below_threshold:
            for model_name, score in below_threshold:
                log.error(f"\n  🚨 Regression suite abaixo de 80% para {model_name} ({score*100:.1f}%)")
            sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()

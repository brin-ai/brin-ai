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
import os
import sys
from datetime import datetime
from pathlib import Path

# Garante que o diretório raiz está no path
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from langchain_ollama import ChatOllama

from src.agents.correction_agent import CorrectionAgent
from src.agents.planning_agent import PlanningAgent
from src.agents.steps_agent import StepsAgent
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
        help="Desativa CodeQualityGrader (LLM). Útil quando o Ollama não está disponível.",
    )
    parser.add_argument(
        "--no-coverage-grader",
        action="store_true",
        help="Desativa StepCoverageGrader.",
    )

    # Modelo
    parser.add_argument("--model",      "-m",  default="qwen2.5-coder:14b")
    parser.add_argument("--ollama-url",        default="http://localhost:11434")
    parser.add_argument("--eval-model",        default=None,
                        help="Modelo para o CodeQualityGrader (default: mesmo que --model)")

    # Pipeline
    parser.add_argument("--max-attempts",      type=int, default=4)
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
    log.info(f"  Modelo       : {args.model}")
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

    # ── Inicializa LLM e pipeline ──────────────────────────────────────────
    log.info(f"\n🤖 Inicializando agentes...")
    llm = ChatOllama(
        model       = args.model,
        base_url    = args.ollama_url,
        temperature = 0.1,
        num_ctx     = 32768,
    )

    pipeline = Pipeline(
        planning_agent   = PlanningAgent(llm),
        steps_agent      = StepsAgent(llm),
        correction_agent = CorrectionAgent(llm),
        max_attempts     = args.max_attempts,
        docker_timeout   = args.timeout,
        dry_run          = args.dry_run,
    )

    # ── Configura graders ──────────────────────────────────────────────────
    log.info(f"\n🎯 Configurando graders...")
    graders = [CucumberGrader()]
    log.info(f"  + CucumberGrader [code]")

    if not args.no_coverage_grader:
        graders.append(StepCoverageGrader())
        log.info(f"  + StepCoverageGrader [code]")

    graders.append(EfficiencyGrader(max_attempts=args.max_attempts))
    log.info(f"  + EfficiencyGrader [code]")

    if not args.no_llm_grader:
        eval_model = args.eval_model or args.model
        eval_llm   = (
            llm if eval_model == args.model
            else ChatOllama(model=eval_model, base_url=args.ollama_url, temperature=0.0)
        )
        graders.append(CodeQualityGrader(llm=eval_llm))
        log.info(f"  + CodeQualityGrader [model] ({eval_model})")
    else:
        log.info(f"  - CodeQualityGrader [DESATIVADO]")

    # ── Executa harness ────────────────────────────────────────────────────
    harness = EvaluationHarness(
        pipeline    = pipeline,
        graders     = graders,
        max_workers = args.max_workers,
        verbose     = not args.quiet,
    )

    log.info(f"\n🚀 Iniciando avaliação ({len(suite)} tasks × {args.trials} trials)...\n")
    result = harness.run_suite(suite, n_trials=args.trials)

    # ── Relatório e salvamento ─────────────────────────────────────────────
    reporter = EvalReporter(verbose=True)
    reporter.print_report(result)
    reporter.save_json(result, output_path)

    log.info(f"\n  📝 Log salvo em : {log_path}")
    log.info(f"  💾 JSON salvo em: {output_path}")

    # ── Exit code ──────────────────────────────────────────────────────────
    # Falha CI/CD se regression suite tiver sucesso < 80%
    if args.suite_type == "regression":
        sr = result.aggregate.get("success_rate", 0.0)
        if sr < 0.80:
            log.error(f"\n  🚨 Regression suite abaixo de 80% ({sr*100:.1f}%) — saindo com código 1")
            sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()

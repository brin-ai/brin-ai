#!/usr/bin/env python3
"""
BrinAI — Geração automática de step definitions Cucumber via LLM (OpenRouter).

Arquitetura de três agentes:
  PlanningAgent    → analisa o snapshot e cria um ExecutionPlan
  UnifiedStepsAgent → gera step definitions do zero a partir do plano
  CorrectionAgent  → corrige com base no erro + histórico acumulado

Uso:
  python src/main.py data/sample.jsonl
  python src/main.py data/sample.jsonl --model openai/gpt-5-mini --max-attempts 4
  python src/main.py data/sample.jsonl -r meu-repo --dry-run
"""

from __future__ import annotations

import json
import argparse
import sys
import os
import uuid

# Garante que o diretório raiz do projeto está no path para imports absolutos
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from datetime import datetime
from pathlib import Path
from typing import Any, List

from src.agents.planning_agent import PlanningAgent
from src.agents.unified_steps_agent import UnifiedStepsAgent
from src.agents.correction_agent import CorrectionAgent
from src.core.pipeline import Pipeline
from src.core.docker_runner import docker_prune
from src.core.llm_costs import aggregate_pipeline_costs, format_cost_usd
from src.core.model_config import (
    create_llm,
    get_valid_coder_families,
    resolve_model_selection,
)
from src.utils.logger import log, setup_logger


# ═══════════════════════════════════════════════════════════════════
# Dataset loader
# ═══════════════════════════════════════════════════════════════════

def _load_dataset(path: str) -> List[dict]:
    p = Path(path)
    with open(p, encoding="utf-8") as f:
        if p.suffix == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        raw = json.load(f)
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and "repositories" in raw:
        return raw["repositories"]
    return [raw]


def _metric_value(metrics: dict | None, group: str, key: str) -> int:
    return int(((metrics or {}).get(group) or {}).get(key, 0) or 0)


def _latest_attempt_metrics(result: dict[str, Any]) -> dict | None:
    if result.get("cucumber_metrics"):
        return result.get("cucumber_metrics")
    attempts = result.get("attempts_log") or []
    for attempt in reversed(attempts):
        metrics = attempt.get("cucumber_metrics")
        if metrics:
            return metrics
    return None


def _sum_metric(metrics_list: List[dict], group: str, key: str) -> int:
    return sum(_metric_value(metrics, group, key) for metrics in metrics_list)


def _cost_summary_line(cost_summary: dict[str, Any]) -> str:
    return (
        f"{format_cost_usd(cost_summary.get('cost_usd'))} | "
        f"tokens={cost_summary.get('total_tokens', 0)} | "
        f"transações c/ custo="
        f"{cost_summary.get('transactions_with_cost', 0)}/{cost_summary.get('transactions', 0)}"
    )


def _build_rag_debug_results(results: List[dict[str, Any]]) -> List[dict[str, Any]]:
    """Extrai somente o material de debug RAG salvo por execução/tentativa."""
    debug_results: List[dict[str, Any]] = []
    for result in results:
        attempts = result.get("attempts_log") or []
        rag_entries = [
            attempt.get("rag_debug")
            for attempt in attempts
            if isinstance(attempt, dict) and isinstance(attempt.get("rag_debug"), dict)
        ]
        if not rag_entries and isinstance(result.get("rag_debug"), list):
            rag_entries = [
                entry for entry in result.get("rag_debug") or []
                if isinstance(entry, dict)
            ]
        if not rag_entries:
            continue
        debug_results.append({
            "repository": result.get("repository"),
            "language": result.get("language"),
            "scenario_name": result.get("scenario_name"),
            "snapshot_path": result.get("snapshot_path"),
            "run_id": result.get("run_id"),
            "model_name": result.get("model_name"),
            "provider": result.get("provider"),
            "rag_enabled": result.get("rag_enabled"),
            "rag_mode": result.get("rag_mode"),
            "success": result.get("success"),
            "attempts": result.get("attempts"),
            "rag_debug": rag_entries,
        })
    return debug_results


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="BrinAI — Geração automática de step definitions Cucumber (3 agentes)."
    )
    parser.add_argument("dataset",              help="Arquivo .jsonl ou .json com snapshots")
    parser.add_argument("--output",    "-o",    default="agent_results.json")
    parser.add_argument("--log",       "-l",    default=None,
                        help="Arquivo de log .txt (default: logs/agent_<timestamp>.txt)")
    
    # ── Configuração de modelo ──
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument(
        "--model", "-m", default=None,
        help="Nome específico do modelo (ex: openai/gpt-5-mini). Sobrescreve --model-size"
    )
    model_group.add_argument(
        "--model-size", choices=["small", "medium", "large", "all"],
        default=None,
        help="Categoria de modelos: small (7b) | medium (14b) | large (30b+) | all (todos)"
    )
    model_group.add_argument(
        "--model-family",
        action="append",
        default=None,
        help=(
            "Família registrada de modelos (ex: qwen2.5-coder). "
            "Por padrão seleciona small+medium+large configurados; pode repetir a flag."
        ),
    )
    model_group.add_argument(
        "--benchmark-valid-coder-families",
        action="store_true",
        help="Executa benchmark com todas as famílias coder válidas registradas",
    )
    parser.add_argument(
        "--family-tier",
        choices=["small", "medium", "large", "all"],
        default="all",
        help="Faixa usada com --model-family ou --benchmark-valid-coder-families",
    )
    
    parser.add_argument(
        "--openrouter-url",
        default="https://openrouter.ai/api/v1",
        help="Base URL da API OpenRouter",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434", help=argparse.SUPPRESS)
    parser.add_argument("--max-attempts",       type=int, default=4)
    parser.add_argument("--generation-samples", type=int, default=1,
                        help="Best-of-N na geração: nº de amostras (MESMO modelo) "
                             "selecionadas pelo gate. 1 = single-shot (default).")

    # ── Timeouts separados ──
    parser.add_argument(
        "--llm-timeout", type=int, default=300,
        help="Timeout para chamadas LLM em segundos (default: 300s = 5min)"
    )
    parser.add_argument(
        "--docker-timeout", "--timeout", type=int, default=600,
        help="Timeout para execução Docker em segundos (default: 600s = 10min)"
    )
    
    parser.add_argument("--filter-repo", "-r",  default=None)
    parser.add_argument("--filter-lang",        default=None, help="nodejs | java | ruby")
    parser.add_argument("--dry-run",            action="store_true")
    parser.add_argument("--no-prune",           action="store_true",
                        help="Não executa cleanup Docker após snapshots")
    parser.add_argument("--prune-per-snapshot", action="store_true",
                        help="Compatibilidade: cleanup após cada snapshot já é o padrão")
    parser.add_argument(
        "--correction-mode",
        choices=["baseline_json_diff", "search_replace_first"],
        default="baseline_json_diff",
        help="Estratégia de correção incremental",
    )
    parser.add_argument(
        "--benchmark-correction",
        action="store_true",
        help="Executa A/B obrigatório entre baseline_json_diff e search_replace_first",
    )
    
    # ── RAG ──
    parser.add_argument("--use-rag",            action="store_true",
                        help="Habilita RAG (Retrieval-Augmented Generation)")
    parser.add_argument("--rag-populate",       action="store_true",
                        help="Popula o vector store antes de executar (requer --use-rag)")
    
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path  = args.log or f"logs/agent_{timestamp}.txt"
    setup_logger(log_path)

    run_start = datetime.now()
    log.info(f"{'═'*70}")
    log.info(f"🚀 BrinAI — Multi-Agent Step Definition Generator")
    log.info(f"{'═'*70}")
    log.info(f"  📝 Log        : {log_path}")
    log.info(f"  📅 Início     : {run_start.strftime('%Y-%m-%d %H:%M:%S')}")
    requested_model_label = (
        args.model
        or (",".join(args.model_family) if args.model_family else None)
        or args.model_size
        or ("valid-coder-families" if args.benchmark_valid_coder_families else None)
        or "default"
    )
    log.info(f"  🤖 Modelo     : {requested_model_label}  ({args.openrouter_url})")
    log.info(f"  📂 Dataset    : {args.dataset}")
    log.info(f"  💾 Saída      : {args.output}")
    log.info(f"  🔁 Tentativas : {args.max_attempts} | ⏱ LLM: {args.llm_timeout}s | Docker: {args.docker_timeout}s")
    log.info(f"  🏗️  Agentes    : PlanningAgent → UnifiedStepsAgent → CorrectionAgent")
    if args.dry_run:
        log.info(f"  🔬 Modo       : DRY-RUN (sem execução Docker)")
    if args.no_prune:
        log.info(f"  ⚠️  Docker cleanup desativado (--no-prune)")
    else:
        log.info(f"  🧹 Docker cleanup: após cada snapshot (preserva brin-ai-redis-rag)")
        if args.prune_per_snapshot:
            log.info(f"     --prune-per-snapshot mantido por compatibilidade")
    log.info(f"  🩹 Correction mode: {args.correction_mode}")
    log.info(f"{'═'*70}")

    # ── Determina modelos a usar ──────────────────────────────────────────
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
    
    log.info(f"  🤖 Modelo(s): {', '.join(str(m) for m in model_configs)}")
    if args.model_family:
        log.info(f"  🧬 Família(s): {', '.join(args.model_family)} | faixa={args.family_tier}")
    elif args.benchmark_valid_coder_families:
        valid_families = ", ".join(sorted(get_valid_coder_families().keys()))
        log.info(f"  🧬 Benchmark famílias coder válidas: {valid_families} | faixa={args.family_tier}")
    
    # ── RAG Setup ──────────────────────────────────────────────────────────
    if args.use_rag:
        log.info(f"{'─'*70}")
        log.info(f"  📚 RAG: Habilitado (matriz rag_off + rag_on)")
        
        # Verifica se precisa popular
        if args.rag_populate:
            log.info(f"  🔄 Populando vector store...")
            try:
                from scripts.populate_rag import populate_rag
                success = populate_rag(dataset_path="data/RAGDataset.jsonl", force=False)
                if not success:
                    log.error(f"  ❌ Falha ao popular RAG. Use: python scripts/populate_rag.py")
                    return
                log.info(f"  ✅ Vector store populado")
            except Exception as e:
                log.error(f"  ❌ Erro ao popular RAG: {e}")
                log.error(f"     Execute manualmente: python scripts/populate_rag.py")
                return
        else:
            log.info(f"  ℹ️  Usando vector store existente")
            log.info(f"     Para popular: adicione --rag-populate")
        
        # Verifica conexão com Redis
        try:
            import redis
            client = redis.Redis(host='localhost', port=6379, decode_responses=False)
            client.ping()
            log.info(f"  ✅ Redis conectado (localhost:6379)")
        except Exception as e:
            log.error(f"  ❌ Redis não acessível: {e}")
            log.error(f"     Execute: docker-compose up -d")
            return
        
        log.info(f"{'─'*70}")
    else:
        log.info(f"  📚 RAG: Desabilitado (use --use-rag para habilitar)")
    
    # ── Carrega dataset ────────────────────────────────────────────────────
    entries = _load_dataset(args.dataset)
    if args.filter_repo:
        entries = [e for e in entries if args.filter_repo in e.get("repository", "")]
        log.info(f"  🔍 Filtro repo: '{args.filter_repo}' → {len(entries)} entrada(s)")
    if args.filter_lang:
        entries = [e for e in entries if args.filter_lang.lower() in e.get("language", "").lower()]
        log.info(f"  🔍 Filtro lang: '{args.filter_lang}' → {len(entries)} entrada(s)")
    log.info(f"\n  📦 {len(entries)} snapshot(s) carregado(s)\n")

    # ── Executa pipeline (ordem: snapshot -> modelo -> rag_mode -> correction_mode) ──
    all_results = []
    baseline_rows: list = []  # métricas (baseline gwt) — embutidas em cada result e no CSV
    rag_modes = [False, True] if args.use_rag else [False]
    correction_modes = (
        ["baseline_json_diff", "search_replace_first"]
        if args.benchmark_correction
        else [args.correction_mode]
    )

    model_llms = {}
    for i_model, model_config in enumerate(model_configs, 1):
        llm = create_llm(
            model_config,
            ollama_url=args.ollama_url,
            openrouter_url=args.openrouter_url,
            request_timeout=args.llm_timeout,
        )
        model_llms[model_config.model_name] = llm
        capabilities = getattr(llm, "_brin_capabilities", None)
        log.info(f"\n{'═'*80}")
        log.info(f"🚀 MODELO {i_model}/{len(model_configs)}: {model_config.model_name}")
        log.info(f"   Provider: {model_config.provider} | Temperatura: {model_config.temperature}")
        if capabilities:
            log.info(
                f"   Capabilities: tools={capabilities.supports_tools} "
                f"json_mode={capabilities.supports_json_mode} "
                f"prefill={capabilities.supports_prefill_assistant}"
            )
        log.info(f"{'═'*80}")

    for i, entry in enumerate(entries, 1):
        repo = entry.get("repository", f"entry_{i}")
        log.info(f"\n{'═'*90}")
        log.info(f"📂 SNAPSHOT {i}/{len(entries)}")
        log.info(f"📦 Repositório: {repo}")
        log.info(
            f"🧪 Matriz: {len(model_configs)} modelo(s) × {len(rag_modes)} modo(s) RAG"
            f" × {len(correction_modes)} estratégia(s)"
        )
        log.info(f"{'═'*90}")

        try:
            for model_config in model_configs:
                llm = model_llms[model_config.model_name]
                for rag_enabled in rag_modes:
                    for correction_mode in correction_modes:
                        effective_correction_mode = correction_mode
                        supports_json_mode = bool(
                            getattr(model_config.capabilities, "supports_json_mode", False)
                        )
                        if correction_mode == "baseline_json_diff" and not supports_json_mode:
                            if args.benchmark_correction:
                                log.info(
                                    "⏭️  Pulando baseline_json_diff: modelo sem suporte confiável a JSON mode."
                                )
                                continue
                            effective_correction_mode = "search_replace_first"
                            log.info(
                                "↪️  Ajustando correction_mode para search_replace_first "
                                "(modelo sem suporte confiável a JSON mode)."
                            )
                        rag_label = "rag_on" if rag_enabled else "rag_off"
                        run_id = f"{timestamp}-{i:03d}-{model_config.model_name.replace(':', '_')}-{rag_label}-{uuid.uuid4().hex[:8]}"

                        log.info(f"\n{'─'*90}")
                        log.info(
                            f"▶ MODELO={model_config.model_name} | RAG={rag_label} | "
                            f"CORRECTION={effective_correction_mode} | RUN={run_id}"
                        )
                        log.info(f"{'─'*90}")

                        planning_agent = PlanningAgent(llm, timeout_seconds=args.llm_timeout)
                        generation_agent = UnifiedStepsAgent(llm, timeout_seconds=args.llm_timeout)
                        correction_agent = CorrectionAgent(llm, timeout_seconds=args.llm_timeout)

                        pipeline = Pipeline(
                            planning_agent=planning_agent,
                            generation_agent=generation_agent,
                            correction_agent=correction_agent,
                            llm=llm,
                            max_attempts=args.max_attempts,
                            docker_timeout=args.docker_timeout,
                            llm_timeout=args.llm_timeout,
                            dry_run=args.dry_run,
                            use_specialized_agents=True,
                            use_rag=rag_enabled,
                            correction_mode=effective_correction_mode,
                            generation_samples=args.generation_samples,
                        )
                        pipeline.set_execution_context(
                            model_name=model_config.model_name,
                            provider=model_config.provider,
                            run_id=run_id,
                            rag_enabled=rag_enabled,
                        )

                        res = pipeline.run(entry)
                        res["run_id"] = run_id
                        res["model_name"] = model_config.model_name
                        res["provider"] = model_config.provider
                        res["rag_enabled"] = rag_enabled
                        res["rag_mode"] = rag_label
                        res["correction_mode"] = effective_correction_mode
                        res["model_config"] = {
                            "model_name": model_config.model_name,
                            "provider": model_config.provider,
                            "family": model_config.family,
                            "specialization": model_config.specialization,
                            "size_tier": model_config.size_tier,
                            "temperature": model_config.temperature,
                            "capabilities": model_config.capabilities.to_dict(),
                        }
                        # Insumos de avaliação (ground truth) persistidos no result para
                        # tornar as métricas AUDITÁVEIS/recomputáveis a partir do JSON salvo:
                        #   compute_row(res, res["_eval_inputs"])  reproduz a linha do baseline.
                        # São eval-only — NÃO vão para prompt algum (ver contamination-boundary).
                        res["_eval_inputs"] = {
                            "feature_content": entry.get("feature_content", ""),
                            "scenario_name": entry.get("scenario_name", ""),
                            "step_definition_matches": entry.get("step_definition_matches", []),
                            "snapshot_step_definition_file": entry.get("snapshot_step_definition_file"),
                            "step_definitions_files": entry.get("step_definitions_files", []),
                        }
                        # Métricas no formato do baseline gwt, embutidas no próprio result
                        # (vão para o agent_results.json) e reaproveitadas no CSV.
                        try:
                            from src.eval.baseline_metrics import compute_row
                            res["baseline_metrics"] = compute_row(res, entry)
                            baseline_rows.append(res["baseline_metrics"])
                        except Exception as _bm_exc:
                            log.warning(f"  ⚠️  Falha ao computar baseline_metrics: {_bm_exc}")

                        all_results.append(res)
        finally:
            if not args.dry_run and not args.no_prune:
                log.info(f"\n🧹 Cleanup Docker após snapshot {i}/{len(entries)}...")
                docker_prune()

    run_llm_cost = aggregate_pipeline_costs(all_results)
    output_path = Path(args.output)
    summary_path = output_path.with_name(f"{output_path.stem}_summary{output_path.suffix or '.json'}")
    run_summary = {
        "generated_at": datetime.now().isoformat(),
        "result_count": len(all_results),
        "success_count": sum(1 for r in all_results if r.get("success")),
        "failed_count": sum(1 for r in all_results if not r.get("success")),
        "llm_cost": run_llm_cost,
    }

    # ── Salva resultados ───────────────────────────────────────────────────
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    tool_traces_path = output_path.with_name(f"{output_path.stem}_tool_traces.json")
    tool_trace_results = [
        {
            "repository": result.get("repository"),
            "language": result.get("language"),
            "scenario_name": result.get("scenario_name"),
            "snapshot_path": result.get("snapshot_path"),
            "run_id": result.get("run_id"),
            "model_name": result.get("model_name"),
            "provider": result.get("provider"),
            "rag_mode": result.get("rag_mode"),
            "success": result.get("success"),
            "attempts": result.get("attempts"),
            "best_attempt": result.get("best_attempt")
            or ((result.get("best_attempt_tool_trace") or {}).get("attempt")),
            "best_attempt_tool_trace": result.get("best_attempt_tool_trace"),
            "tool_trace": result.get("tool_trace"),
            "replay": {
                "tool_trace_path": (result.get("replay") or {}).get("tool_trace_path"),
                "metadata_path": (result.get("replay") or {}).get("metadata_path"),
            },
        }
        for result in all_results
        if result.get("tool_trace")
    ]
    with open(tool_traces_path, "w", encoding="utf-8") as f:
        json.dump(tool_trace_results, f, indent=2, ensure_ascii=False)
    run_summary["tool_trace_path"] = str(tool_traces_path)

    rag_debug_path = output_path.with_name(f"{output_path.stem}_rag_debug.json")
    rag_debug_results = _build_rag_debug_results(all_results)
    with open(rag_debug_path, "w", encoding="utf-8") as f:
        json.dump(rag_debug_results, f, indent=2, ensure_ascii=False)
    run_summary["rag_debug_path"] = str(rag_debug_path)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)

    # ── CSV de métricas no formato do baseline gwt (mesmas linhas do JSON) ──
    try:
        from src.eval.baseline_metrics import write_baseline_csv
        metrics_csv_path = output_path.with_name(f"{output_path.stem}_metrics.csv")
        write_baseline_csv(baseline_rows, metrics_csv_path)
    except Exception as _csv_exc:
        log.warning(f"  ⚠️  Falha ao gerar CSV de métricas baseline: {_csv_exc}")

    # ── Resumo final ───────────────────────────────────────────────────────
    run_end   = datetime.now()
    elapsed   = run_end - run_start
    elapsed_s = int(elapsed.total_seconds())
    ok        = sum(1 for r in all_results if r.get("success"))
    failed    = len(all_results) - ok

    success_metrics = [
        _latest_attempt_metrics(r)
        for r in all_results
        if r.get("success") and _latest_attempt_metrics(r)
    ]
    latest_metrics = [
        metrics
        for metrics in (_latest_attempt_metrics(r) for r in all_results)
        if metrics
    ]
    failed_latest_metrics = [
        _latest_attempt_metrics(r)
        for r in all_results
        if not r.get("success") and _latest_attempt_metrics(r)
    ]
    failed_without_cucumber = sum(
        1 for r in all_results
        if not r.get("success") and not _latest_attempt_metrics(r)
    )

    success_sc_passed = _sum_metric(success_metrics, "scenarios", "passed")
    success_sc_total = _sum_metric(success_metrics, "scenarios", "total")
    success_st_passed = _sum_metric(success_metrics, "steps", "passed")
    success_st_total = _sum_metric(success_metrics, "steps", "total")

    latest_sc_passed = _sum_metric(latest_metrics, "scenarios", "passed")
    latest_sc_total = _sum_metric(latest_metrics, "scenarios", "total")
    latest_st_passed = _sum_metric(latest_metrics, "steps", "passed")
    latest_st_total = _sum_metric(latest_metrics, "steps", "total")

    failed_sc_passed = _sum_metric(failed_latest_metrics, "scenarios", "passed")
    failed_sc_total = _sum_metric(failed_latest_metrics, "scenarios", "total")
    failed_st_passed = _sum_metric(failed_latest_metrics, "steps", "passed")
    failed_st_total = _sum_metric(failed_latest_metrics, "steps", "total")

    log.info(f"\n{'═'*70}")
    log.info(f"📋  RESUMO FINAL")
    log.info(f"{'═'*70}")
    log.info(f"  Total execuções  : {len(all_results)}")
    log.info(f"  ✅ Sucesso        : {ok}")
    log.info(f"  ❌ Falhou         : {failed}")
    if all_results:
        log.info(f"  Taxa de sucesso  : {ok/len(all_results)*100:.1f}%")
    log.info(f"")
    if success_sc_total:
        log.info(f"  🥒 Scenarios OK   : {success_sc_passed}/{success_sc_total} passed  (execuções bem-sucedidas)")
        log.info(f"  🥒 Steps OK       : {success_st_passed}/{success_st_total} passed  (execuções bem-sucedidas)")
    if latest_sc_total:
        log.info(f"  🥒 Scenarios ult. : {latest_sc_passed}/{latest_sc_total} passed  (última tentativa com métrica)")
        log.info(f"  🥒 Steps ult.     : {latest_st_passed}/{latest_st_total} passed  (última tentativa com métrica)")
    if failed_sc_total:
        log.info(f"  🥒 Falhas c/ metr.: scenarios {failed_sc_passed}/{failed_sc_total}, steps {failed_st_passed}/{failed_st_total}")
    if failed_without_cucumber:
        log.info(f"  🥒 Falhas s/ metr.: {failed_without_cucumber} execução(ões) sem output Cucumber parseável")
    log.info(f"")
    log.info(f"  ⏱️  Tempo total    : {elapsed_s // 60}m {elapsed_s % 60}s")
    log.info(f"  💸 Custo LLM       : {_cost_summary_line(run_llm_cost)}")
    if run_llm_cost.get("missing_cost_transactions"):
        log.info(
            "  💸 Sem custo       : "
            f"{run_llm_cost.get('missing_cost_transactions')} transação(ões) sem custo retornado pelo provider"
        )
    log.info(f"  📅 Início         : {run_start.strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"  📅 Fim            : {run_end.strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"  💾 Resultados     : {args.output}")
    log.info(f"  💾 Resumo         : {summary_path}")
    log.info(f"  🔎 RAG debug      : {rag_debug_path}")
    log.info(f"  📝 Log            : {log_path}")
    
    # ── Resumo por modelo (se múltiplos modelos) ───────────────────────────
    if len(model_configs) > 1:
        log.info(f"\n{'─'*70}")
        log.info(f"📊 RESUMO POR MODELO")
        log.info(f"{'─'*70}")
        for model_cfg in model_configs:
            model_results = [r for r in all_results if r.get("model_name") == model_cfg.model_name]
            if not model_results:
                continue
            model_success = sum(1 for r in model_results if r.get("success"))
            model_failed = len(model_results) - model_success
            success_rate = (100 * model_success / len(model_results)) if model_results else 0
            avg_attempts = sum(r.get("attempts", 0) for r in model_results) / len(model_results) if model_results else 0
            model_cost = aggregate_pipeline_costs(model_results)
            log.info(f"\n  🔮 {model_cfg.model_name} [{model_cfg.family}/{model_cfg.size_tier}]")
            log.info(f"     Execuções: {len(model_results)}")
            log.info(f"     Sucesso: {model_success} ({success_rate:.1f}%)")
            log.info(f"     Falhas: {model_failed}")
            log.info(f"     Média de tentativas: {avg_attempts:.1f}")
            log.info(f"     Custo LLM: {_cost_summary_line(model_cost)}")
        family_names = sorted({cfg.family for cfg in model_configs if cfg.family})
        if len(family_names) > 1:
            log.info(f"\n{'─'*70}")
            log.info("🧬 RESUMO POR FAMÍLIA")
            log.info(f"{'─'*70}")
            for family_name in family_names:
                family_results = [r for r in all_results if (r.get("model_config") or {}).get("family") == family_name]
                if not family_results:
                    continue
                family_success = sum(1 for r in family_results if r.get("success"))
                family_rate = (100 * family_success / len(family_results)) if family_results else 0
                log.info(f"  {family_name:<18} {family_success}/{len(family_results)} ({family_rate:.1f}%)")

    if args.use_rag:
        log.info(f"\n{'─'*70}")
        log.info(f"📚 RESUMO RAG ON/OFF")
        log.info(f"{'─'*70}")
        for rag_label in ("rag_off", "rag_on"):
            rag_results = [r for r in all_results if r.get("rag_mode") == rag_label]
            if not rag_results:
                continue
            rag_success = sum(1 for r in rag_results if r.get("success"))
            rag_rate = (100 * rag_success / len(rag_results)) if rag_results else 0
            rag_cost = aggregate_pipeline_costs(rag_results)
            log.info(
                f"  {rag_label:<8} {rag_success}/{len(rag_results)} ({rag_rate:.1f}%) "
                f"| custo={format_cost_usd(rag_cost.get('cost_usd'))} "
                f"| tokens={rag_cost.get('total_tokens', 0)}"
            )
        log.info(f"\n{'─'*70}")

    if args.benchmark_correction:
        baseline = [r for r in all_results if r.get("correction_mode") == "baseline_json_diff"]
        cat_edit = [r for r in all_results if r.get("correction_mode") == "search_replace_first"]
        baseline_sr = (sum(1 for r in baseline if r.get("success")) / len(baseline)) if baseline else 0.0
        cat_edit_sr = (sum(1 for r in cat_edit if r.get("success")) / len(cat_edit)) if cat_edit else 0.0
        baseline_noop = [r.get("patch_metrics", {}).get("no_op_rate", 0.0) for r in baseline]
        cat_edit_noop = [r.get("patch_metrics", {}).get("no_op_rate", 0.0) for r in cat_edit]
        baseline_noop_avg = (sum(baseline_noop) / len(baseline_noop)) if baseline_noop else 0.0
        cat_edit_noop_avg = (sum(cat_edit_noop) / len(cat_edit_noop)) if cat_edit_noop else 0.0

        log.info(f"\n{'─'*70}")
        log.info("📊 A/B CORRECTION BENCHMARK")
        log.info(f"{'─'*70}")
        log.info(f"  baseline_json_diff  success_rate={baseline_sr*100:.1f}%  no_op_rate={baseline_noop_avg*100:.1f}%")
        log.info(f"  search_replace_first success_rate={cat_edit_sr*100:.1f}%  no_op_rate={cat_edit_noop_avg*100:.1f}%")
        if cat_edit_sr >= baseline_sr and cat_edit_noop_avg <= baseline_noop_avg:
            log.info("  ✅ Gate de não-regressão atendido para cat+edit.")
        else:
            log.info("  ⚠️  Gate de não-regressão NÃO atendido para cat+edit.")
        log.info(f"{'─'*70}")


    if failed:
        log.info(f"\n  ❌ Snapshots que falharam:")
        for r in all_results:
            if not r.get("success"):
                log.info(
                    f"     • {r['repository']}  "
                    f"[{r.get('attempts', '?')} tentativa(s)]  "
                    f"— {r.get('error', '')[:80]}"
                )

    log.info(f"{'═'*70}\n")


if __name__ == "__main__":
    main()

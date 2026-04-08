#!/usr/bin/env python3
"""
BrinAI — Geração automática de step definitions Cucumber via LLM (Ollama).

Arquitetura de três agentes:
  PlanningAgent    → analisa o snapshot e cria um ExecutionPlan
  StepsAgent       → gera step definitions do zero a partir do plano
  CorrectionAgent  → corrige com base no erro + histórico acumulado

Uso:
  python src/main.py data/sample.jsonl
  python src/main.py data/sample.jsonl --model qwen2.5-coder:14b --max-attempts 4
  python src/main.py data/sample.jsonl -r meu-repo --dry-run
"""

from __future__ import annotations

import json
import argparse
import sys
import os

# Garante que o diretório raiz do projeto está no path para imports absolutos
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from datetime import datetime
from pathlib import Path
from typing import List

from langchain_ollama import ChatOllama

from src.agents.planning_agent import PlanningAgent
from src.agents.steps_agent import StepsAgent
from src.agents.correction_agent import CorrectionAgent
from src.core.pipeline import Pipeline
from src.core.docker_runner import docker_prune
from src.core.model_config import (
    get_models_by_size,
    get_model_by_name,
    get_default_model,
    create_llm,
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
        help="Nome específico do modelo (ex: qwen2.5-coder:14b). Sobrescreve --model-size"
    )
    model_group.add_argument(
        "--model-size", choices=["small", "medium", "large", "all"],
        default=None,
        help="Categoria de modelos: small (7b) | medium (14b) | large (30b+) | all (todos)"
    )
    
    parser.add_argument("--ollama-url",         default="http://localhost:11434")
    parser.add_argument("--max-attempts",       type=int, default=4)
    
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
                        help="Não executa docker system prune após cada snapshot")
    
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
    log.info(f"  🤖 Modelo     : {args.model}  ({args.ollama_url})")
    log.info(f"  📂 Dataset    : {args.dataset}")
    log.info(f"  💾 Saída      : {args.output}")
    log.info(f"  🔁 Tentativas : {args.max_attempts} | ⏱ LLM: {args.llm_timeout}s | Docker: {args.docker_timeout}s")
    log.info(f"  🏗️  Agentes    : PlanningAgent → StepsAgent → CorrectionAgent")
    if args.dry_run:
        log.info(f"  🔬 Modo       : DRY-RUN (sem execução Docker)")
    if args.no_prune:
        log.info(f"  ⚠️  Docker prune desativado (--no-prune)")
    log.info(f"{'═'*70}")

    # ── Determina modelos a usar ──────────────────────────────────────────
    if args.model:
        # Modelo específico fornecido
        model_config = get_model_by_name(args.model)
        if not model_config:
            # Se não encontrado na config, cria um novo ModelConfig
            from src.core.model_config import ModelConfig
            model_config = ModelConfig(model_name=args.model)
            log.info(f"  ⚠️  Modelo '{args.model}' não encontrado na configuração, usando padrões")
        model_configs = [model_config]
    elif args.model_size:
        # Categoria de tamanho fornecida
        model_configs = get_models_by_size(args.model_size)
    else:
        # Usa modelo padrão
        model_configs = [get_default_model()]
    
    log.info(f"  🤖 Modelo(s): {', '.join(str(m) for m in model_configs)}")
    
    # ── RAG Setup ──────────────────────────────────────────────────────────
    if args.use_rag:
        log.info(f"{'─'*70}")
        log.info(f"  📚 RAG: Habilitado")
        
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

    # ── Executa pipeline para cada modelo × snapshot ──────────────────────
    all_results = []
    
    for i_model, model_config in enumerate(model_configs, 1):
        # Banner destacado mostrando modelo atual
        log.info(f"\n{'═'*80}")
        log.info(f"🚀 MODELO {i_model}/{len(model_configs)}: {model_config.model_name}")
        log.info(f"   Provider: {model_config.provider} | Temperatura: {model_config.temperature}")
        log.info(f"   💾 Trajetórias serão salvas em: output/trajectories/{model_config.model_name.replace(':', '_')}/")
        log.info(f"{'═'*80}\n")
        
        # ── Inicializa LLM e agentes ───────────────────────────────────────
        llm = create_llm(model_config, ollama_url=args.ollama_url)

        planning_agent   = PlanningAgent(llm, timeout_seconds=args.llm_timeout)
        steps_agent      = StepsAgent(llm, timeout_seconds=args.llm_timeout)
        correction_agent = CorrectionAgent(llm, timeout_seconds=args.llm_timeout)

        pipeline = Pipeline(
            planning_agent=planning_agent,
            steps_agent=steps_agent,
            correction_agent=correction_agent,
            llm=llm,  # NOVO: passa LLM para criar agentes especializados
            max_attempts=args.max_attempts,
            docker_timeout=args.docker_timeout,
            llm_timeout=args.llm_timeout,
            dry_run=args.dry_run,
            use_specialized_agents=True,  # NOVO: habilita agentes especializados
            use_rag=args.use_rag,  # NOVO: habilita RAG
        )
        
        # NOVO: Define o nome do modelo para salvar trajetórias
        pipeline.set_model_name(model_config.model_name)

        log.info(f"  ✅ Agentes inicializados com modelo: {model_config.model_name}")
        log.info(f"  ✅ PlanningAgent | StepsAgent | CorrectionAgent | TrajectorySaver\n")

        # ── Executa pipeline para cada snapshot ───────────────────────────
        for i, entry in enumerate(entries, 1):
            repo = entry.get("repository", f"entry_{i}")
            log.info(f"\n{'─'*80}")
            log.info(f"📂 SNAPSHOT {i}/{len(entries)} | MODELO: {model_config.model_name}")
            log.info(f"📦 Repositório: {repo}")
            log.info(f"{'─'*80}")

            res = pipeline.run(entry)
            # Adiciona model_name ao resultado
            res["model_name"] = model_config.model_name
            res["model_config"] = {
                "model_name": model_config.model_name,
                "provider": model_config.provider,
                "temperature": model_config.temperature,
            }
            all_results.append(res)

            if not args.dry_run and not args.no_prune:
                docker_prune()
        
        # ── Resumo do modelo ───────────────────────────────────────────────
        model_results = [r for r in all_results if r.get("model_name") == model_config.model_name]
        model_success = sum(1 for r in model_results if r.get("success"))
        model_failed = len(model_results) - model_success
        
        log.info(f"\n{'═'*80}")
        log.info(f"📊 RESUMO DO MODELO: {model_config.model_name}")
        log.info(f"   ✅ Sucesso: {model_success}/{len(model_results)} ({100*model_success/len(model_results) if model_results else 0:.1f}%)")
        log.info(f"   ❌ Falhas: {model_failed}/{len(model_results)}")
        log.info(f"   💾 Trajetórias salvas em: output/trajectories/{model_config.model_name.replace(':', '_')}/")
        log.info(f"{'═'*80}\n")

    # ── Salva resultados ───────────────────────────────────────────────────
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # ── Resumo final ───────────────────────────────────────────────────────
    run_end   = datetime.now()
    elapsed   = run_end - run_start
    elapsed_s = int(elapsed.total_seconds())
    ok        = sum(1 for r in all_results if r.get("success"))
    failed    = len(all_results) - ok

    total_sc_passed = sum(
        (r.get("cucumber_metrics") or {}).get("scenarios", {}).get("passed", 0)
        for r in all_results
    )
    total_sc_total = sum(
        (r.get("cucumber_metrics") or {}).get("scenarios", {}).get("total", 0)
        for r in all_results
    )
    total_st_passed = sum(
        (r.get("cucumber_metrics") or {}).get("steps", {}).get("passed", 0)
        for r in all_results
    )
    total_st_total = sum(
        (r.get("cucumber_metrics") or {}).get("steps", {}).get("total", 0)
        for r in all_results
    )

    log.info(f"\n{'═'*70}")
    log.info(f"📋  RESUMO FINAL")
    log.info(f"{'═'*70}")
    log.info(f"  Total snapshots  : {len(all_results)}")
    log.info(f"  ✅ Sucesso        : {ok}")
    log.info(f"  ❌ Falhou         : {failed}")
    if all_results:
        log.info(f"  Taxa de sucesso  : {ok/len(all_results)*100:.1f}%")
    log.info(f"")
    if total_sc_total:
        log.info(f"  🥒 Scenarios      : {total_sc_passed}/{total_sc_total} passed")
        log.info(f"  🥒 Steps          : {total_st_passed}/{total_st_total} passed")
    log.info(f"")
    log.info(f"  ⏱️  Tempo total    : {elapsed_s // 60}m {elapsed_s % 60}s")
    log.info(f"  📅 Início         : {run_start.strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"  📅 Fim            : {run_end.strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"  💾 Resultados     : {args.output}")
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
            
            log.info(f"\n  🔮 {model_cfg.model_name}")
            log.info(f"     Execuções: {len(model_results)}")
            log.info(f"     Sucesso: {model_success} ({success_rate:.1f}%)")
            log.info(f"     Falhas: {model_failed}")
            log.info(f"     Média de tentativas: {avg_attempts:.1f}")
            log.info(f"     💾 Trajetórias: output/trajectories/{model_cfg.model_name.replace(':', '_')}/")
        
        log.info(f"\n{'─'*70}")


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

# Project Status

**Status: Final version.** Source review: 2026-11-03. This page documents the delivered capabilities and known implementation limits of BrinAI.

## Supported Workflow

BrinAI generates Cucumber step definitions for JavaScript, TypeScript, Java, and Ruby. Three LLM agents perform planning, generation, and correction. A LangGraph pipeline coordinates local validation, Docker execution, retries, and result collection.

The graph contains `plan`, `attempt`, `execute`, and `finish`. Planning occurs at the start; execution failures route to another attempt, an infrastructure retry, or finalization. See [ARCHITECTURE.md](./ARCHITECTURE.md).

## Providers and Model Selection

[model_config.py](../src/core/model_config.py) currently configures:

- **Default/active catalog:** OpenRouter with `openai/gpt-5-mini`.
- **Size selection:** `small` and `all` select the active model; `medium` and `large` have no active entries.
- **Explicit legacy families:** Ollama registrations such as `qwen2.5-coder`, `codellama`, and `qwen3` remain available for selection.
- **Explicit Gemini model:** `gemini-2.5-flash` remains registered separately from the active catalog.

These are repository configurations, not a statement that every external model endpoint has been tested or is currently available. Provider credentials and services must be supplied for the selected route.

## RAG

`src/main.py --use-rag` runs both `rag_off` and `rag_on`. `--rag-populate` invokes population from the local `data/RAGDataset.jsonl` input. Generation uses semantic retrieval with feature-group reranking; correction uses semantic retrieval. The additional 60/30/10 hybrid API is not the default generation path.

The planner does not receive RAG context directly. Repository semantic search is a separate tool and can be used without the Redis corpus. See [RAG.md](./RAG.md) for setup, thresholds, and actual-use diagnostics.

## CLI and Artifact Map

| Command or component | Role |
|----------------------|------|
| `python -B src/main.py DATASET` | Main generation pipeline |
| `python -B src/eval_runner.py DATASET` | Repeated-trial evaluation and graders |
| `python -B scripts/populate_rag.py --dataset DATASET` | Populate the Redis index |
| `scripts/rescore_from_results.py` | Recompute metrics from saved results |
| `scripts/backfill_openrouter_cost.py` | Recover available OpenRouter generation costs |
| `python -m pytest tests` | Run repository tests |

The main CLI defaults to `agent_results.json` in the working directory. Summary, CSV, tool-trace, and RAG-debug filenames share its stem. `make run` instead selects `output/agents_results.json`.

Trajectories default to `output/trajectories/`. Data, logs, output, and local analysis figures are excluded from Git. No analysis notebook is included in this checkout. Supply datasets and snapshot copies locally; the pipeline writes generated code into the selected target file.

## Evaluation Boundaries

The evaluation CLI registers Cucumber, coverage, efficiency, and optional model-based quality graders. `ReproductionGrader` exists but is not registered by that CLI. `--no-llm-grader` disables only the quality judge. A dry run still uses the generation pipeline and is not a test-execution result.

The main CLI creates a fresh pipeline per matrix entry. The evaluation CLI reuses a pipeline per model, so repository history can persist across its tasks/trials. In-memory state does not survive a process restart. Trajectory paths can be reused across experiments. See [EVAL.md](./EVAL.md) for success definitions and reproducibility details.

## Measurements

Dataset sizes, test counts, success rates, and costs depend on the checkout and experiment. Old local totals are not maintained here as project-wide results. Compute measurements from a named dataset and its saved artifacts, recording the source revision and configuration.

Use [CHANGES.md](./CHANGES.md) for the final consolidation and implementation history, and [README.md](./README.md) for the documentation index.

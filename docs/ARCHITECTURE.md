# BrinAI Architecture

Reviewed against the source on 2026-11-03. For the design narrative, see [BrinAI.md](../BrinAI.md); for commands, see the [root README](../README.md).

## Runtime Components

| Component | Responsibility | Source |
|-----------|----------------|--------|
| Main CLI | Load snapshots and run the model/RAG/correction-policy matrix | [main.py](../src/main.py) |
| Pipeline | Control attempts, validation, execution, and final reporting | [pipeline.py](../src/core/pipeline.py) |
| PlanningAgent | Build an ExecutionPlan from project facts and an LLM strategy | [planning_agent.py](../src/agents/planning_agent.py) |
| UnifiedStepsAgent | Generate the complete target file | [unified_steps_agent.py](../src/agents/unified_steps_agent.py) |
| CorrectionAgent | Generate patches or a replacement file from feedback | [correction_agent.py](../src/agents/correction_agent.py) |
| Local gate | Check candidate language, syntax, coverage, and supported project constraints | [pre_execution_gate.py](../src/core/pre_execution_gate.py) |
| Docker runner | Run snapshot commands and collect logs | [docker_runner.py](../src/core/docker_runner.py) |
| Cucumber parser | Extract runtime outcomes and recognize passing summaries | [cucumber_parser.py](../src/utils/cucumber_parser.py) |
| RAG manager | Retrieve reference examples for generation and correction | [rag_manager.py](../src/rag/rag_manager.py) |
| Trajectory saver | Save attempt artifacts and replay metadata | [trajectory_saver.py](../src/core/trajectory_saver.py) |

There are three LLM agents. The in-loop evaluator is implemented by the gate, runtime, parser, and pipeline policies. The optional `CodeQualityGrader` belongs to the separate evaluation harness.

## Graph and Routing

The compiled LangGraph workflow has four named nodes. Each node returns state updates and, where needed, a `Command` selecting the next node.

```mermaid
flowchart TD
    start([START]) --> plan[plan]
    plan -->|ExecutionPlan ready| attempt[attempt]
    plan -->|Planning failure| finish[finish]
    attempt -->|Candidate ready| execute[execute]
    attempt -->|Retryable generation failure| attempt
    attempt -->|Budget exhausted or terminal failure| finish
    execute -->|Code or gate failure, budget remains| attempt
    execute -->|Retryable infrastructure failure| execute
    execute -->|Success, dry run, or stopping condition| finish
    finish --> stop([END])
```

- `plan` calls the planner, records its telemetry, loads repository history, and prepares the attempt state.
- `attempt` performs initial generation, fresh generation after repeated failures, or correction. It can compare locally ranked candidates.
- `execute` prepares and writes the target file, runs local checks, and executes Docker unless dry-run mode is enabled. Error handling distinguishes candidate failures from retryable infrastructure failures.
- `finish` assembles results, selects the best observed attempt where applicable, and saves final metadata.

There is no execution-to-planner edge. The graph may stop before Docker when planning, generation, or local validation fails.

## Agent Contracts and Tools

The planner's LLM response contains `strategy` and `warnings`. Python code constructs the rest of the `ExecutionPlan`: target path, language, scenario steps, dependency and project context, and execution commands.

The generation agent returns a complete source file. The correction agent returns JSON diffs, search/replace blocks, or complete code depending on the selected route. The pipeline applies and validates these outputs.

Each agent uses LangChain `create_agent` and an in-memory checkpointer. Tool availability, JSON-mode handling, context recovery, and output parsing depend on model capabilities and the implementation. A configured tool is available for the model to call; it is not necessarily invoked on every attempt.

The exact tool lists and repository-access behavior are documented in [LITERATURE_TEST_TOOLS.md](./LITERATURE_TEST_TOOLS.md).

## Language and Validation

[LanguageRouter](../src/core/language_router.py) uses the target extension and nearby build files to select language context, including subprojects in monorepos. The supported step-generation targets are JavaScript/TypeScript, Java, and Ruby. Python helper validators in the repository do not constitute a supported Python generation workflow.

The gate combines language guards, syntax validation, static step coverage, and available project checks. Check results include skipped or unavailable tooling. Static pattern coverage can be incomplete for dynamic expressions and does not replace runtime testing.

The Docker runner and Cucumber parser determine execution outcomes. Passing Cucumber summaries take precedence over certain later container-exit failures. When Cucumber summaries are unavailable, the runner also uses exit status and log heuristics, so retain the logs and metrics supporting a reported result.

## Correction and Candidate Selection

[ErrorAnalysis and ErrorHistory](../src/core/error_analysis.py) classify failures and consolidate prior attempts. [diff_system.py](../src/core/diff_system.py) parses and applies incremental changes. [patch_reranker.py](../src/core/patch_reranker.py) compares candidate code using gate outcomes, step coverage, edit size, similarity, fault-location hints, and strategy preferences.

The main CLI supports two correction policies: `baseline_json_diff` and `search_replace_first`. Unsupported JSON-mode combinations are adjusted or skipped by the main CLI. Repeated error categories can force fresh generation; the best-attempt logic retains stronger observed results when later attempts regress.

## RAG Boundaries

RAG is optional and provides context directly to generation and correction. Planning uses repository context and its own tools. The default generation route is semantic retrieval with feature-group reranking; correction uses the basic semantic retriever. The separate hybrid scoring method is available in the code but is not called by the default feature-aware route. See [RAG.md](./RAG.md) for exact defaults and setup.

Repository semantic search is a separate tool: it indexes the target repository in memory and does not require the external Redis RAG corpus.

## State and Memory Lifetimes

| State | Lifetime and scope |
|-------|--------------------|
| `PipelineState` | One workflow invocation, with an in-memory workflow checkpointer |
| Agent messages | Agent checkpointers, addressed by agent thread IDs |
| Local error history | Attempts within the current run |
| Repository error history | Repository namespace in the current pipeline's `InMemoryStore` |
| Saved artifacts | Files written by the trajectory saver and CLI |

The main CLI creates a new pipeline for each matrix entry. The evaluation CLI reuses one pipeline per model across tasks/trials. Repository-history reuse therefore differs between these entry points. Neither in-memory backend survives a process restart.

## Artifacts and Replay

The main CLI writes a result array and companion summary, metrics, tool-trace, and RAG-debug files. Their names derive from `--output`. The evaluation CLI writes a different suite-report schema.

Attempt artifacts default to `output/trajectories/<model>_<rag_mode>/<repository>/<scenario>/`, with sanitized path components. They include code, attempt metadata, error logs when present, `metadata.json`, and `tool_trace.json`. Replay manifests point to those files; they do not package the model service, container images, datasets, or every external dependency needed to reproduce a run.

RAG modes have separate model-directory suffixes, but paths omit run identifiers and correction policies. Repeated trials or policy comparisons can therefore reuse paths. Use separate workspaces or preserve output directories between experiments when retaining comparable trajectories. The pipeline writes the target step-definition file, so evaluation inputs should be disposable snapshot copies.

## Source Checks

Relevant regression coverage includes [pipeline state](../tests/test_pipeline_langgraph_state.py), [language routing](../tests/test_language_router.py), [repository grounding](../tests/test_repo_grounding.py), [local gates](../tests/test_pre_execution_gate.py), [candidate ranking](../tests/test_patch_reranker.py), [Docker outcomes](../tests/test_docker_runner.py), and [replay manifests](../tests/test_replay_manifest.py).

These links identify existing checks; they are not a claim that the full test suite or external integrations have been run for this documentation update.

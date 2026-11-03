# BrinAI — Multi-Agent Generation of BDD Step Definitions

This document describes the final version of BrinAI, reviewed against the repository implementation on 2026-11-03. Use the [README](./README.md) for setup, [project status](./docs/PROJECT_STATUS.md) for delivered behavior and limits, and [evaluation guide](./docs/EVAL.md) for interpreting results.

## 1. System Overview

BrinAI generates BDD step definitions for repository snapshots containing Gherkin features, a target scenario, project source code, step-file information, and Docker execution commands. It supports JavaScript, TypeScript, Java, and Ruby. The output includes the generated code, execution results, attempt history, and available telemetry.

The system has three LLM agents: `PlanningAgent`, `UnifiedStepsAgent`, and `CorrectionAgent`. Evaluation within the generation loop is implemented by ordinary code: the pre-execution gate, Docker runner, Cucumber parser, error analysis, and patch ranking. The separate evaluation CLI can also invoke a model-based code-quality grader after a pipeline run.

The agents use LangChain's `create_agent` interface for tool-assisted interactions. LangGraph controls the outer workflow through four nodes: `plan`, `attempt`, `execute`, and `finish`. Planning happens at the start; generation, execution, and correction repeat within the attempt budget. There is no automatic edge back to the planning node after an execution failure.

```mermaid
flowchart TD
    input[Repository snapshot] --> plan[PlanningAgent]
    plan --> attempt[Generate or correct a candidate]
    attempt --> gate[Local validation]
    gate -->|Accepted| docker[Docker execution]
    gate -->|Rejected, budget remains| attempt
    docker -->|Code failure, budget remains| attempt
    docker -->|Retryable infrastructure failure| docker
    docker -->|Success or stopping condition| finish[Finalize results and artifacts]
    gate -->|Budget exhausted| finish
    rag[Optional retrieved examples] -.-> attempt
```

*Figure 1. Simplified generation and repair loop. The exact node transitions and error paths are documented in [ARCHITECTURE.md](./docs/ARCHITECTURE.md).*

ReAct, SWE-agent, and MetaGPT provide related research on tool use and specialized agent roles. Their published results concern their own systems and benchmarks; they do not establish that BrinAI outperforms a single-prompt baseline. See the [agent-workflow references](./docs/REFERENCES.md#agent-workflows).

## 2. PlanningAgent — Planning from Repository Context

### 2.1 Role and design

The planner converts a snapshot into an `ExecutionPlan`. Deterministic helpers inspect build files, identify the target language and runtime, collect dependencies, extract scenario steps including applicable `Background` steps, resolve the target file, and assemble project context. The LLM supplies an implementation strategy and project-specific warnings.

This separation keeps facts available from the repository outside the model's free-form response. It is an implementation choice, not a guarantee that every inferred dependency, scenario boundary, or target path is correct.

### 2.2 Tools and context

Planning tools expose scenario-step extraction, dependency resolution, existing step examples, focal source context, and assertion suggestions. Focal context uses scenario terms and source-code heuristics to select relevant lines. It is distinct from the embedding-based repository search exposed to generation and correction.

Existing step definitions provide style and hook examples. Repository tools are configured to hide the designated target file; that safeguard does not by itself establish separation between an external RAG corpus and an evaluation dataset.

### 2.3 Output contract

The model is asked for a JSON object containing `strategy` and `warnings`. The surrounding Python code constructs the full `ExecutionPlan`, including steps, paths, dependencies, and Docker commands. When strategy generation cannot produce a usable response, the planner has a deterministic fallback.

The prompt asks the model to consider setup and teardown when the feature contains shared state or a `Background`. Any repository error history available in the current pipeline instance is added to the plan. The lifetime of that history depends on how the pipeline is instantiated, as described in Section 6.

Implementation: [planning_agent.py](./src/agents/planning_agent.py), [project_info.py](./src/core/project_info.py), and [project_tools.py](./src/agents/project_tools.py).

## 3. Generation and Execution

### 3.1 Unified generation

`UnifiedStepsAgent` produces a complete target file. It adapts prompts and optional prefills to the detected language, HTTP libraries, assertion framework, module conventions, and Java target class or package where applicable. Context can include the execution plan, existing project examples, source snippets, tool responses, and retrieved examples.

The prompt asks for executable code using the project's real interfaces. Local checks reject several forms of incomplete output, language contamination, empty step bodies, and low-fidelity substitutes for the system under test. These are targeted checks; passing them is not proof of behavioral correctness.

With `--generation-samples N`, the pipeline can generate multiple candidates with the same model and select among them using local gate results before Docker execution. This differs from running `N` complete evaluation trials.

### 3.2 Local validation and Docker

The execution stage normalizes the candidate, writes the target file, and applies local checks before running the snapshot's Docker commands. Checks include language, syntax, step coverage, and supported project/toolchain checks. Availability and outcomes are recorded in gate metadata.

A gate rejection supplies structured feedback for another attempt. An accepted candidate proceeds to Docker unless dry-run mode is enabled. Docker logs are parsed for scenario and step outcomes and for error signals used by subsequent correction attempts.

Passing Cucumber summaries can establish functional success even if a supporting container later exits with a nonzero code. This is success under the executed tests, not proof that all possible behaviors are correct. Dry-run success only records completion of the generation path without Docker validation.

### 3.3 Candidate ranking and repeated failures

The pipeline can compare correction candidates using local validity, coverage, edit size, similarity to the previous file, fault-localization hints, and strategy preferences. A higher local score does not guarantee that the candidate will pass the tests.

Repeated error categories can trigger fresh generation rather than another incremental patch. The pipeline also tracks the best observed attempt so that final reporting can retain useful results when a later attempt regresses.

Implementation: [unified_steps_agent.py](./src/agents/unified_steps_agent.py), [pipeline.py](./src/core/pipeline.py), [pre_execution_gate.py](./src/core/pre_execution_gate.py), and [patch_reranker.py](./src/core/patch_reranker.py).

## 4. CorrectionAgent — Repair from Execution Feedback

### 4.1 Role and inputs

The correction agent repairs candidates after local validation or runtime failures. Its inputs can include the plan, current code, error logs, fault-localization context, previous attempts, tool feedback, and optional retrieved examples. It operates on the target step-definition file; the pipeline controls application and validation of the result.

Error history consolidates repeated failures and extracts information such as invalid imports or prior unsuccessful strategies. Full-file correction may also request a reflection on previous failures when enough history is available. That reflection is model-generated guidance, not a verified root-cause analysis.

### 4.2 Correction modes

The implementation supports three repair representations:

- **JSON diffs:** structured operations such as replacement, insertion, deletion, and append.
- **Search/replace blocks:** explicit old and new text with delimiters.
- **Full regeneration:** a replacement file when incremental repair is unsuitable or fails.

The CLI offers `baseline_json_diff` and `search_replace_first` policies. Routing also considers model capabilities, the failure category, whether a patch can be applied, and repeated failures. Models without reliable JSON-mode support are routed to search/replace by the main CLI; the corresponding JSON baseline is skipped during correction-policy benchmarking.

Implementation: [correction_agent.py](./src/agents/correction_agent.py), [diff_system.py](./src/core/diff_system.py), and [error_analysis.py](./src/core/error_analysis.py).

## 5. Retrieval-Augmented Generation

RAG supplies reference examples during generation and correction. The current pipeline does not inject RAG context directly into the planning agent. This use of retrieved context is related to RAG research, but its effect on BrinAI must be measured on a defined evaluation set. See the [retrieval references](./docs/REFERENCES.md#retrieval-and-embeddings).

The population script uses `BDDStepChunker` to extract step definitions and associated metadata from a supplied dataset. Parsing is based on language-specific patterns and can miss unsupported syntax. The resulting chunks are embedded with `all-MiniLM-L6-v2` and stored in a Redis HNSW index. The configured embedding dimension is 384.

There are distinct retrieval paths in the code:

1. **Generation:** `RAGManager` calls `retrieve_feature_aware()`. It retrieves semantic candidates with language and domain filters, groups them by feature name, and ranks them using `0.70 × step similarity + 0.30 × feature-group score`. The group score is the average of up to its three highest-scoring retrieved chunks. This method does not call the hybrid 60/30/10 scorer.
2. **Correction:** `RAGManager` calls the basic semantic retriever with error and code context.
3. **Additional hybrid API:** `HybridBDDRetriever.retrieve()` combines semantic similarity, a BM25-style keyword score, and metadata with default weights of 0.60, 0.30, and 0.10. Its keyword scorer uses a fixed IDF approximation. This API exists, but it is not the default generation route.

The context builder filters and groups examples before injection. Its defaults include a 2,600-character budget, up to two example groups, a normal similarity threshold of 0.55, and a low-confidence tier starting at 0.30. A low-confidence example is labeled as a structural reference; retrieval can also produce no usable context.

These values are code defaults. The repository does not provide a reproducible calibration study establishing that they are optimal. Likewise, a `rag_on` label alone does not prove that examples reached the model: inspect retrieval status, selected examples, and the assembled context in the RAG debug artifacts.

Implementation and setup: [RAG.md](./docs/RAG.md).

## 6. Memory and Observability

The outer workflow and individual agents use in-memory checkpoints. The pipeline also has an `InMemoryStore` containing repository-scoped failure history. These structures do not persist across process restarts.

Repository-history reuse requires reuse of the same `Pipeline` instance. The main CLI constructs fresh agents and a new pipeline for each snapshot/model/RAG/correction-policy combination, so that store is not shared across its separate runs. The evaluation CLI reuses a pipeline for tasks and trials within a model evaluation, which changes the memory lifecycle and should be recorded when interpreting repeated trials.

`ErrorHistory` accumulates attempt-level feedback within a run. `TrajectorySaver` writes generated code, error logs, metadata, prompt artifacts when captured, and tool traces to disk. These artifacts preserve observable execution data; they are not a complete record of a model's internal reasoning or a guarantee of deterministic replay.

Trajectory directories are based on model, RAG mode, repository, and scenario names. Their paths omit the run identifier and correction policy, so repeated trials or policy comparisons can reuse artifact paths. Preserve each experiment's artifacts separately when comparing runs.

Implementation: [trajectory_saver.py](./src/core/trajectory_saver.py), [agent_telemetry.py](./src/agents/agent_telemetry.py), and [tool_trace.py](./src/core/tool_trace.py).

## 7. Evaluation and Research Scope

The main CLI exports per-run results, summary counts, baseline-compatible metrics, tool traces, and RAG debug records. The evaluation CLI adds tasks, repeated trials, graders, and pass@k-style reporting. Their output schemas and options differ; see [EVAL.md](./docs/EVAL.md).

Claims about success rates, token savings, speedups, or the effect of RAG require an identified dataset, model configuration, execution budget, and saved results. The documentation therefore describes implemented behavior without treating old local measurements or results from other research systems as BrinAI benchmarks.

The bibliography is maintained in one place: [REFERENCES.md](./docs/REFERENCES.md). [LITERATURE_TEST_TOOLS.md](./docs/LITERATURE_TEST_TOOLS.md) connects the current tool interfaces to relevant testing research.

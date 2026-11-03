# BrinAI - Multi-Agent BDD Step Generator

Multi-agent system for automatically generating **BDD step definitions** (Behavior-Driven Development) using LLMs, LangGraph, repository grounding tools, and test execution in Docker.

**Status: Final version.** See [docs/PROJECT_STATUS.md](./docs/PROJECT_STATUS.md) for the delivered behavior and implementation limits. For the design narrative, read [BrinAI.md](./BrinAI.md). Documentation reviewed on 2026-11-03.

## ✨ Key Features

- 🤖 **Multi-agent system powered by LangGraph**: planning → generation/correction → execution → finalization
- 🛠️ **LangChain tools/ReAct with model capability fallbacks**: native tools when supported; text parsing and direct invocation when needed
- 🔍 **Optional RAG**: semantic retrieval with feature-group reranking for generation, semantic retrieval for correction, and domain filtering. A separate hybrid retrieval API is also available; see [docs/RAG.md](./docs/RAG.md).
- 🌍 **Multiple languages**: Ruby, Java, JavaScript, and TypeScript
- 🐳 **Docker validation**: isolated execution, retries for infrastructure failures, and cleanup after each snapshot
- 📊 **Auditable metrics**: full JSON results, summary JSON, baseline-compatible CSV, tool traces, LLM costs, and trajectories
- 🎯 **Unified agent**: `UnifiedStepsAgent` generates step definitions for all supported languages
- 🥒 **Cucumber-based functional success**: passing scenario/step summaries are treated as the authoritative source

## 📚 Full Documentation

**📖 [Browse the documentation index in `docs/README.md`](./docs/README.md)**

The documentation describes the final implementation, including its supported capabilities and known limits. [docs/CHANGES.md](./docs/CHANGES.md) records the final consolidation and implementation history.

The documentation covers:

- **Architecture** - System design and components
- **RAG** - Retrieval-Augmented Generation with BDD-specific chunking
- **Agents** - PlanningAgent, UnifiedStepsAgent, CorrectionAgent
- **Evaluation** - Metrics, benchmarks, and comparisons
- **Scientific References** - Primary sources for the design discussion

### Key Documents

| Document | Description |
|-----------|-----------|
| [docs/README.md](./docs/README.md) | **Central index** of documentation and references |
| [docs/PROJECT_STATUS.md](./docs/PROJECT_STATUS.md) | **Supported behavior** of the project, CLI, artifacts, and implementation limits |
| [docs/CHANGES.md](./docs/CHANGES.md) | **Official changelog** for releases and significant changes |
| [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) | Full system architecture |
| [BrinAI.md](./BrinAI.md) | Design narrative and research scope |
| [docs/RAG.md](./docs/RAG.md) | **RAG system** - Setup, retrieval paths, and context selection |
| [docs/LITERATURE_TEST_TOOLS.md](./docs/LITERATURE_TEST_TOOLS.md) | Agent tools and their research context |
| [docs/REFERENCES.md](./docs/REFERENCES.md) | Research and official documentation references |
| [docs/EVAL.md](./docs/EVAL.md) | Evaluation methodology |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    snapshot[Repository snapshot] --> planning[PlanningAgent]
    planning --> candidate[UnifiedStepsAgent or CorrectionAgent]
    candidate --> gate[Local validation]
    gate -->|Accepted| docker[Docker execution]
    gate -->|Rejected, budget remains| candidate
    docker -->|Code failure, budget remains| candidate
    docker -->|Retryable infrastructure failure| docker
    docker -->|Success or stopping condition| finish[Results and artifacts]
    gate -->|Budget exhausted| finish
    rag[Optional RAG context] -.-> candidate
```

**Execution flow**:

1. **PlanningAgent**: analyzes the feature file and generates an ExecutionPlan
2. **UnifiedStepsAgent**: generates step definitions, optionally using RAG
3. **Local gate**: checks syntax, language, step coverage, and risk signals before Docker execution
4. **Docker execution**: runs tests in an isolated container
5. **CorrectionAgent**: fixes errors using JSON diffs, search/replace, or full regeneration
6. **Best attempt + trajectory tracking**: preserves the best observed attempt and saves trajectories and tool traces

---

## Supported Languages

| Language   | Automatically Detected Variants                 | Build File |
|-------------|------------------------------------------------|-----------------|
| `nodejs`    | TypeScript or JavaScript; ts-node, babel-node, node | `package.json` / `tsconfig.json` |
| `java`      | JUnit 4, JUnit 5, or TestNG; Maven or Gradle    | `pom.xml` / `build.gradle` |
| `ruby`      | RSpec, Minitest, or default                    | `Gemfile`       |

---

## Installation

**Prerequisites:** Python 3.10+, Docker, and an OpenRouter account/API key. Redis Stack is required for RAG-enabled runs.

```bash
# 1. Clone the repository and install dependencies
git clone <repo>
cd brin-ai
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Set your OpenRouter API key
export OPENROUTER_API_KEY="your-key-here"

# 3. Optional: start Redis for RAG
docker-compose up -d
```

---

## Usage

Datasets and repository snapshots must be supplied locally; they are not included in Git. The examples below assume you have placed a dataset at `data/sample.jsonl`. RAG population also requires `data/RAGDataset.jsonl`. Use disposable snapshot copies because the pipeline writes the selected target step-definition file.

```bash
# Basic run
python -B src/main.py data/sample.jsonl

# With options
python -B src/main.py data/sample.jsonl \
    --model openai/gpt-5-mini \
    --max-attempts 4 \
    --output results.json \
    --filter-lang nodejs

# Full active catalog in this checkout (openai/gpt-5-mini)
python -B src/main.py data/sample.jsonl \
    --model-size all

# Select a registered model family
python -B src/main.py data/sample.jsonl \
    --model-family qwen2.5-coder

# Benchmark all valid coding model families
python -B src/main.py data/sample.jsonl \
    --benchmark-valid-coder-families

# Best-of-N generation
python -B src/main.py data/sample.jsonl \
    --generation-samples 3

# RAG off/on matrix, populating Redis before execution
python -B src/main.py data/sample.jsonl \
    --use-rag \
    --rag-populate

# Dry run (generate code without running Docker)
python -B src/main.py data/sample.jsonl --dry-run
```

**CLI options:**

| Argument           | Default                 | Description                          |
|--------------------|-------------------------|--------------------------------------|
| `dataset`          | _(required)_            | `.jsonl` or `.json` file             |
| `--model`          | `openai/gpt-5-mini`      | Specific model, registered or inferred by name |
| `--openrouter-url` | `https://openrouter.ai/api/v1` | OpenRouter API base URL       |
| `--model-size`     | _(none)_                | `small` \| `medium` \| `large` \| `all`; the active catalog only contains `small` |
| `--model-family`   | _(none)_                | Registered family, e.g. `qwen2.5-coder` |
| `--benchmark-valid-coder-families` | `False` | Run all valid coding model families |
| `--family-tier`    | `all`                   | Tier used with `--model-family` or family benchmarks |
| `--max-attempts`   | `4`                     | Maximum attempts per snapshot       |
| `--generation-samples` | `1`                 | Best-of-N generation, selected by the local gate |
| `--llm-timeout`    | `300`                   | LLM timeout in seconds              |
| `--docker-timeout` / `--timeout` | `600`      | Docker timeout in seconds           |
| `--output`         | `agent_results.json`    | JSON results file                   |
| `--log`            | `logs/agent_<ts>.txt`    | Log file                            |
| `--filter-repo`    | _(none)_                | Filter by repository name substring |
| `--filter-lang`    | _(none)_                | `nodejs` \| `java` \| `ruby`         |
| `--dry-run`        | `False`                 | Skip Docker execution               |
| `--no-prune`       | `False`                 | Skip Docker cleanup after each snapshot |
| `--prune-per-snapshot` | `False`             | Compatibility flag: cleanup after each snapshot is already the default |
| `--correction-mode` | `baseline_json_diff`   | `baseline_json_diff` \| `search_replace_first` |
| `--benchmark-correction` | `False`           | Run an A/B benchmark of correction strategies |
| `--use-rag`        | `False`                 | Run the `rag_off` + `rag_on` matrix for each snapshot/model |
| `--rag-populate`   | `False`                 | Populate the Redis vector store before execution; requires `--use-rag` |

A dry run still uses the agents and local checks and can write the target file; it skips Docker and does not establish functional test success. For repeated-trial evaluation and supplementary graders, see [docs/EVAL.md](./docs/EVAL.md).

---

## Dataset Format

A `.jsonl` file contains one JSON object per line. The example below is formatted across multiple lines for readability:

```json
{
  "repository": "org_repo-name",
  "language": "nodejs",
  "snapshot_path": "/abs/path/to/snapshot",
  "feature_content": "Feature: Login\n  Scenario: ...\n    Given ...",
  "scenario_name": "Register with valid credentials",
  "step_definitions_files": [
    {
      "name": "controller.steps.ts",
      "path": "tests/.../controller.steps.ts",
      "abs_path": "/abs/path/to/file",
      "content": ""
    }
  ],
  "system_code_files": [
    { "name": "User.ts", "path": "src/User.ts", "content": "..." }
  ],
  "commands": ["docker-compose -f docker-compose.test.yml up --abort-on-container-exit"]
}
```

---

## 📖 Project Structure

Key version-controlled files and directories are shown below. Package initializers and some supporting modules are omitted for readability.

```text
brin-ai/
├── .env.example                     # Environment variable template
├── .gitignore                       # Local data, output, and environment exclusions
├── Makefile                         # Pipeline, evaluation, RAG, and test commands
├── README.md                        # Project overview and usage
├── BrinAI.md                        # Research and design notes
├── requirements.txt                 # Python dependencies
├── docker-compose.yml               # Redis Stack service for RAG
├── src/
│   ├── main.py                      # Step generation CLI
│   ├── eval_runner.py               # Evaluation CLI
│   ├── agents/
│   │   ├── planning_agent.py        # Execution planning
│   │   ├── unified_steps_agent.py   # Step generation for all supported languages
│   │   ├── correction_agent.py      # Error-driven correction and diffs
│   │   ├── project_tools.py         # Repository grounding and validation tools
│   │   ├── tool_runtime.py          # Tool execution and text fallback
│   │   └── agent_telemetry.py       # Agent usage and tool telemetry
│   ├── core/
│   │   ├── pipeline.py              # LangGraph pipeline orchestration
│   │   ├── docker_runner.py         # Container execution and cleanup
│   │   ├── pre_execution_gate.py    # Local validation before Docker
│   │   ├── language_router.py       # Detection from target and nearby build files
│   │   ├── model_config.py          # Model catalog and capabilities
│   │   ├── openrouter_wrapper.py    # OpenRouter integration
│   │   ├── gemini_wrapper.py        # Gemini integration
│   │   ├── error_analysis.py        # Error history and analysis
│   │   ├── patch_reranker.py        # Local ranking of patch candidates
│   │   ├── llm_costs.py             # LLM usage and cost accounting
│   │   └── trajectory_saver.py      # Attempt artifacts and replay metadata
│   ├── eval/
│   │   ├── baseline_metrics.py      # Baseline-compatible metrics and CSV export
│   │   ├── harness.py               # Evaluation execution
│   │   ├── suite.py                 # Capability and regression suites
│   │   ├── task.py                  # Evaluation task definitions
│   │   ├── metrics.py               # Aggregated evaluation metrics
│   │   ├── reporter.py              # Evaluation reports
│   │   └── graders/                 # Cucumber, coverage, quality, and other graders
│   ├── rag/
│   │   ├── bdd_chunker.py           # BDD-specific chunking
│   │   ├── context_builder.py       # Retrieval context for agent prompts
│   │   ├── domain_inference.py      # UI/API/DB/CLI domain inference
│   │   ├── embeddings.py            # Embedding generation
│   │   ├── hybrid_retriever.py      # Feature-aware reranking and hybrid retrieval APIs
│   │   ├── rag_manager.py           # RAG initialization and retrieval coordination
│   │   ├── rag_system.py            # Dataset loading and shared RAG data models
│   │   ├── retriever.py             # Retriever interface
│   │   └── vector_store.py          # Redis vector store
│   └── utils/
│       ├── cucumber_parser.py       # Cucumber output parsing
│       ├── code_extractor.py        # Code extraction and sanitization
│       ├── logger.py                # Logging setup
│       └── timeout.py               # Timeout helpers
├── tests/                          # Automated regression tests
├── scripts/
│   ├── populate_rag.py              # Populate the Redis RAG index
│   ├── rescore_from_results.py      # Recompute metrics from saved results
│   └── backfill_openrouter_cost.py  # Backfill costs for saved OpenRouter runs
└── docs/                           # Maintained guides and embedded diagrams
    ├── README.md                   # Documentation index
    ├── PROJECT_STATUS.md           # Supported workflow and implementation limits
    ├── CHANGES.md                  # Release history
    ├── ARCHITECTURE.md             # System architecture
    ├── RAG.md                      # RAG system
    ├── EVAL.md                     # Evaluation methodology
    ├── LITERATURE_TEST_TOOLS.md     # Agent tools and research context
    └── REFERENCES.md               # Scientific references
```

Local inputs and generated artifacts are excluded from Git. Their layout depends on the datasets you supply and the commands you run:

```text
brin-ai/
├── data/                           # Locally supplied datasets
│   ├── sample.jsonl                # Example input path used above
│   ├── GivenWhenThenVerifiedLite.jsonl  # Default input for Makefile targets
│   └── RAGDataset.jsonl            # Input for RAG index population
├── logs/                           # Generated execution logs
├── figures/                        # Local analysis figures and exports
└── output/                         # Results when this directory is selected
    ├── agents_results.json         # Full results
    ├── agents_results_summary.json # Aggregated summary
    ├── agents_results_metrics.csv  # Baseline-compatible metrics
    ├── agents_results_tool_traces.json  # Tool execution traces
    ├── agents_results_rag_debug.json    # RAG debugging details
    └── trajectories/               # Created when attempts are saved
```

The result filenames above correspond to `--output output/agents_results.json`, also used by `make run`. Create the destination directory before selecting a custom output path. Without `--output`, the CLI writes `agent_results.json` and its companion files to the working directory. Trajectories use `output/trajectories/` by default, independently of `--output`.

---

## Output

The `agent_results.json` file contains an array with one result per run. A simplified example:

```json
[
  {
    "repository": "org_repo",
    "language": "nodejs",
    "success": true,
    "attempts": 2,
    "final_code": "import { Given, When, Then } from '@cucumber/cucumber';\n...",
    "cucumber_metrics": {
      "scenarios": { "passed": 1, "failed": 0, "total": 1 },
      "steps": { "passed": 5, "failed": 0, "total": 5 }
    },
    "elapsed_s": 206,
    "attempts_log": []
  }
]
```

In addition to the main JSON file, the CLI generates:

- `*_summary.json`: run counts, successes/failures, and aggregated LLM costs
- `*_metrics.csv`: baseline-compatible CSV with agent fields (`rag_mode`, tool calls, per-agent costs, winning agent)
- `*_tool_traces.json`: tool sequences by stage/attempt
- `*_rag_debug.json`: RAG retrieval and context debugging details
- `output/trajectories/`: code, metadata, and replay information for each saved attempt

---

## 📚 Scientific References

The [reference list](./docs/REFERENCES.md) collects primary sources on BDD, agent workflows, retrieval, code evaluation, and test generation. [BrinAI.md](./BrinAI.md) explains the system design, and the [tool guide](./docs/LITERATURE_TEST_TOOLS.md) connects its interfaces to related research.

These references provide background; measurements of BrinAI require a defined experiment and saved results. See [docs/EVAL.md](./docs/EVAL.md).

---

## 🤝 Feedback and Reproducibility

For questions or issue reports about this final version:

1. Consult [docs/README.md](./docs/README.md) for the relevant guide
2. Include the source revision, configuration, and steps needed to reproduce the behavior
3. Include relevant logs and results, following [docs/EVAL.md](./docs/EVAL.md)

---

## 📄 License

MIT License.

---

## 📞 Contact

For questions, suggestions, or collaboration, open an issue on GitHub.

---

**Last updated**: 2026-11-03

**Stack**: LangGraph + OpenRouter + optional RAG

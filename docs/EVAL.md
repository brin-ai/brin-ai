# Evaluation and Metrics

Reviewed against the source on 2026-11-03. BrinAI has two entry points with different report formats. Examples below assume locally supplied datasets and repository snapshots.

## Choose the Entry Point

| Entry point | Purpose | Outputs |
|-------------|---------|---------|
| [src/main.py](../src/main.py) | Generation runs across model, RAG, and correction-policy selections | Result array, summary JSON, baseline-compatible CSV, tool traces, RAG debug |
| [src/eval_runner.py](../src/eval_runner.py) | Task suites, repeated trials, and supplementary graders | Evaluation report JSON, console report, logs, pipeline trajectories |

The evaluation CLI does not expose `--use-rag`, `--rag-populate`, or correction-policy benchmarking. Use the main CLI for the RAG off/on matrix.

```bash
# Main pipeline with baseline-compatible metrics and a RAG comparison.
mkdir -p output
python -B src/main.py data/sample.jsonl --use-rag --output output/agents_results.json

# Evaluation suite with three complete trials per task.
python -B src/eval_runner.py data/sample.jsonl --trials 3 --output output/eval_results.json

# Disable only the model-based quality grader.
python -B src/eval_runner.py data/sample.jsonl --no-llm-grader

# Regression mode exits with status 1 if any evaluated model is below 80% success.
python -B src/eval_runner.py data/sample.jsonl --suite-type regression
```

`--no-llm-grader` does not disable the LLM calls used by planning, generation, or correction. `--dry-run` still runs the generation pipeline and local checks, can write the target file, and skips Docker. A dry-run result is not a functional test result.

## Tasks, Trials, and Attempts

An `EvalTask` wraps one snapshot/scenario. A trial is one complete pipeline invocation for that task. Within a trial, `--max-attempts` limits the generation/correction loop. `--generation-samples` controls candidate sampling within generation and is separate from `--trials`.

The [harness](../src/eval/harness.py) wraps each pipeline result in a `Transcript`, applies graders, and aggregates trials into `TaskResult` and `SuiteResult` records. Data structures live in [task.py](../src/eval/task.py).

## What Counts as Success

`Trial.passed` returns the pipeline transcript's `success` field. Grader scores are additional measurements; neither the model-based quality score nor the composite average overrides trial success.

For runtime runs, the pipeline uses [tests_passed()](../src/utils/cucumber_parser.py), including parsed Cucumber summaries and fallback exit/log checks. Passing scenario/step summaries can take precedence over later failures from supporting containers. [baseline_metrics.py](../src/eval/baseline_metrics.py) also recognizes passing Cucumber results when older attempt flags disagree.

Keep these cases separate in analysis:

- A run with passing Cucumber evidence.
- A result determined from fallback exit/log heuristics without parsed Cucumber totals.
- A dry run, whose generation path can set `success=True` without executing tests.
- A failed run, which may still contain partial scenario/step progress or a best observed candidate.

A test pass establishes the observed behavior of the executed suite. It does not establish complete requirements coverage or the correctness of every generated assertion.

## Graders

The evaluation CLI constructs the following grader list:

| Grader | Enabled by default | Measurement |
|--------|--------------------|-------------|
| [CucumberGrader](../src/eval/graders/cucumber.py) | Yes | Weighted execution, scenario, and step outcomes |
| [StepCoverageGrader](../src/eval/graders/coverage.py) | Yes; disable with `--no-coverage-grader` | Static matching between expected steps and generated definitions |
| [EfficiencyGrader](../src/eval/graders/efficiency.py) | Yes | Attempts, elapsed time, and progress across attempts |
| [CodeQualityGrader](../src/eval/graders/quality.py) | Yes; disable with `--no-llm-grader` | Model-based rubric for completeness, correctness, style, parameters, and robustness |

The quality grader uses the selected generation model unless `--eval-model` is supplied. It can mark dimensions as uncertain. Its judgment is supplementary, not an independent runtime check.

[ReproductionGrader](../src/eval/graders/reproduction.py) exists for comparing generated code with a reference, but `eval_runner.py` does not register it by default. The pipeline's effectiveness fields are separate from registering this grader.

## Statistical Metrics

[metrics.py](../src/eval/metrics.py) implements the following for a task with `n` trials and `c` successful trials:

```text
pass@k = 1 - C(n - c, k) / C(n, k), for k <= n
pass^k approximation = (c / n)^k
```

Here `C(a, b)` is the binomial coefficient. `pass@k` estimates the chance of at least one successful sample among `k`; the code's `pass^k` value is a plug-in estimate that all `k` succeed. The pass@k estimator is described by [Chen et al. (2021)](https://arxiv.org/abs/2107.03374).

The harness computes per-task values up to `min(5, n)` by default. Suite `success_rate` is successful trials divided by all trials. The `by_language` success rate instead counts tasks with at least one successful trial. These quantities differ when a task has multiple trials.

`avg_attempts` uses successful trials, while `avg_elapsed_s` uses all trials. Report these denominators when comparing runs.

## Evaluation CLI Options

| Option | Default | Purpose |
|--------|---------|---------|
| `dataset` | Required | JSONL or JSON snapshot dataset |
| `--suite-type` | `capability` | `capability` or `regression` |
| `--suite-name` | Dataset filename stem | Report label |
| `--trials` | `1` | Complete pipeline runs per task |
| `--max-tasks` | None | Limit tasks after filtering |
| `--filter-lang`, `--filter-repo` | None | Restrict the suite |
| `--model`, `--model-size`, `--model-family`, `--benchmark-valid-coder-families` | Default model | Mutually exclusive model selection modes |
| `--family-tier` | `all` | Restrict a selected family tier |
| `--openrouter-url` | `https://openrouter.ai/api/v1` | OpenRouter API base URL |
| `--eval-model` | Generation model | Model for the quality grader |
| `--no-llm-grader` | False | Disable the quality grader only |
| `--no-coverage-grader` | False | Disable the static coverage grader |
| `--max-attempts` | `4` | Attempt budget per trial |
| `--generation-samples` | `1` | Generation candidates per sampling round |
| `--timeout` | `600` | Timeout used for LLM and Docker calls |
| `--max-workers` | `1` | Task concurrency |
| `--dry-run` | False | Skip Docker, retain generation and local checks |
| `--output` | `output/eval_<timestamp>.json` | Evaluation report |
| `--log` | `logs/eval_<timestamp>.txt` | Execution log |
| `--quiet` | False | Reduce detailed logging |

The main CLI instead has separate `--llm-timeout` and `--docker-timeout` options. Consult its table in the [root README](../README.md).

## Artifacts and Reproducibility

Main-CLI companion filenames derive from `--output`. The evaluation reporter saves a single suite schema for one model and a combined report containing `runs` and `summary` for multiple models. Both flows can write trajectory files, including prompt artifacts, tool calls, code, and execution feedback.

Use disposable snapshot copies: the pipeline writes the target file. Trajectory paths include the model, RAG mode, repository, and scenario, but omit run identifiers and correction policies. Preserve artifacts per experiment because later trials or policy comparisons can reuse those paths.

The evaluation CLI reuses a pipeline instance across tasks and trials for a model, including its repository-history store. It does not guarantee independent trials or restore an entire clean container/filesystem environment between them. Use isolated invocations and restored snapshots when independence is required for an experiment. Keep `--max-workers 1` when using shared snapshots and Docker resources.

For an interpretable comparison, record the source revision, dataset and snapshot identities, model/provider settings, RAG corpus and actual retrieval use, trial and attempt budgets, environment, success definition, and raw reports. Missing token/cost metadata should remain identifiable as missing rather than treated as measured zero cost.

No universal success rate or RAG improvement is asserted by this guide. Local outputs are excluded from Git and change between experiments.

## Regression Coverage

Existing tests cover [baseline metrics](../tests/test_baseline_metrics.py), [code-quality grading](../tests/test_code_quality_grader.py), [tool telemetry](../tests/test_agent_telemetry.py), [LLM costs](../tests/test_llm_costs.py), and [replay metadata](../tests/test_replay_manifest.py). Run the repository tests with `python -m pytest tests` when validating implementation changes.

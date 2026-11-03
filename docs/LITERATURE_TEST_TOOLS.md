# Agent Tools and Research Context

Reviewed against [project_tools.py](../src/agents/project_tools.py) on 2026-11-03. These are LangChain tools passed to the agents' `create_agent` calls. The pipeline also uses deterministic context-building helpers around agent invocations.

## Registered Tools

The table follows `get_planning_tools()`, `get_generation_tools()`, and `get_correction_tools()` in the source. Availability does not mean the model calls every tool on every attempt.

| Tool | Planning | Generation | Correction | Purpose |
|------|----------|------------|------------|---------|
| `extract_scenario_steps_tool` | Yes | Yes | No | Extract scenario steps |
| `dependency_resolution_tool` | Yes | Yes | No | Interpret available dependencies |
| `project_step_examples_tool` | Yes | Yes | Yes | Inspect existing step styles and examples |
| `focal_context_tool` | Yes | Yes | Yes | Select scenario-relevant source lines and identifiers |
| `assertion_plan_tool` | Yes | Yes | Yes | Suggest assertion targets and language idioms |
| `language_guard_tool` | No | Yes | Yes | Check candidate language consistency |
| `error_classification_tool` | No | No | Yes | Classify failure logs |
| `patch_scope_tool` | No | No | Yes | Identify a likely repair region |
| `step_coverage_tool` | No | No | Yes | Match expected steps to generated patterns |
| `repo_navigation_tool` | No | Yes | Yes | List, read, or search repository files |
| `repo_symbols_tool` | No | Yes | Yes | Find source symbols |
| `repo_semantic_search_tool` | No | Yes | Yes | Retrieve repository snippets using embeddings |

## Repository Access and Retrieval

The pipeline injects repository context, including the root and designated target file. Repository-navigation tools use that context and reject unavailable or disallowed paths. The target step-definition file is hidden from their reference searches; other existing step files remain available as project context.

`repo_semantic_search_tool` builds an in-memory index over permitted repository snippets. Its cache includes both the repository root and denied targets. If embedding search is unavailable, the tool returns an error suggesting text navigation or symbol search. This index is separate from the external Redis corpus described in [RAG.md](./RAG.md).

Focal context and assertion planning are heuristic helpers. They do not constitute whole-program semantic analysis or verified test oracles. Static step coverage likewise cannot prove that an assertion checks the intended behavior.

## Research Connections

These connections describe the design rationale; they are not claims that BrinAI reproduces the cited systems or their reported gains.

- **Focused context:** Tufano et al., Chen et al.'s ChatUniTest, and Roychowdhury et al. study context selection for unit-test generation. BrinAI's focal-context and repository tools expose relevant project details through a different, BDD-specific implementation.
- **Expected behavior and oracles:** Dinella et al. and Konstantinou et al. examine test-oracle generation. BrinAI's assertion-plan tool supplies suggestions derived from scenario text; runtime test success remains separate from proving the oracle is correct.
- **Generation and repair:** ChatUniTest and TestART study iterative generation, validation, and feedback. BrinAI uses error classification, patch scope, and step coverage to inform its repair loop.

Full titles, dates, and primary-source links are in [REFERENCES.md](./REFERENCES.md#test-generation-and-oracles).

## Telemetry and Checks

[agent_telemetry.py](../src/agents/agent_telemetry.py) captures agent usage and tool events. [tool_runtime.py](../src/agents/tool_runtime.py) provides tool-execution and text-parsing helpers. [tool_trace.py](../src/core/tool_trace.py) assembles pipeline traces exported by the main CLI to `*_tool_traces.json`.

Existing tests cover [tool behavior](../tests/test_project_tools.py), [repository grounding](../tests/test_repo_grounding.py), [agent telemetry](../tests/test_agent_telemetry.py), and [usage accounting](../tests/test_agent_telemetry_usage.py).

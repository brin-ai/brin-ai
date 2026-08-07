# Literature-Grounded Test Tools

This note captures the research rationale behind the deterministic tools added to BrinAI's planning, generation, and correction pipeline.

> Current status, 2026-08-07: the tool surface lives in `src/agents/project_tools.py`, execution telemetry lives in `src/agents/tool_runtime.py` and `src/agents/agent_telemetry.py`, and aggregate traces are exported to `*_tool_traces.json`.

## Why these tools

Recent test-generation literature keeps converging on a few practical ideas:

1. Better results come from focused, concise context instead of dumping entire classes/files into the prompt.
2. Test generation improves when the workflow makes setup/action/assertion structure explicit.
3. Repair loops improve when feedback is structured, especially around missing coverage and invalid oracles/assertions.

BrinAI reflects those ideas through a small tool suite. The original three domain tools remain central:

- `focal_context_tool`
  - Extracts concise, scenario-relevant lines, routes, and identifiers from system code.
  - Goal: give the LLM the smallest useful slice of project context.

- `assertion_plan_tool`
  - Infers likely oracles/assertion kinds from BDD steps and maps them to assertion idioms by language/library.
  - Goal: make expected behaviour explicit instead of letting the model guess assertions from implementation alone.

- `step_coverage_tool`
  - Exposes exact step coverage, missing steps, and matched patterns for generated/corrected files.
  - Goal: support coverage-guided generation and repair loops with deterministic feedback.

## Research threads behind each choice

### 1. Focal / adaptive context

- Tufano et al., *Unit Test Case Generation with Transformers and Focal Context* (arXiv:2009.05617)
  - Shows focal context improves generation quality beyond pretraining alone.

- Chen et al., *ChatUniTest: A Framework for LLM-Based Test Generation* (arXiv:2305.04764)
  - Highlights adaptive focal context and a tool-assisted workflow.

- Roychowdhury et al., *Static Program Analysis Guided LLM Based Unit Test Generation* (arXiv:2503.05394)
  - Argues for concise and precise context derived from analysis rather than large raw inputs.

This motivated `focal_context_tool`.

### 2. Explicit oracles / assertions

- Dinella et al., *TOGA: A Neural Method for Test Oracle Generation* (arXiv:2109.09262)
  - Frames oracle generation as a first-class problem rather than a side effect of test generation.

- Konstantinou et al., *Do LLMs generate test oracles that capture the actual or the expected program behaviour?* (arXiv:2410.21136)
  - Shows LLMs can drift toward asserting observed behaviour unless the expected behaviour is made explicit.

This motivated `assertion_plan_tool`.

### 3. Generation-validation-repair and coverage-guided feedback

- Chen et al., *ChatUniTest* (arXiv:2305.04764)
  - Uses generation-validation-repair loops.

- Gu et al., *TestART: Improving LLM-based Unit Testing via Co-evolution of Automated Generation and Repair Iteration* (arXiv:2408.03095)
  - Emphasizes coverage-guided feedback and iterative repair.

This motivated `step_coverage_tool` and its use inside correction prompts.

## Current tool surface

The current code also includes:

- `extract_scenario_steps_tool`
- `project_step_examples_tool`
- `dependency_resolution_tool`
- `error_classification_tool`
- `language_guard_tool`
- `patch_scope_tool`
- `repo_navigation_tool`
- `repo_symbols_tool`
- `repo_semantic_search_tool`

These extend the same research rationale: reduce hallucinated APIs, expose failure structure, and make repository grounding observable before generation or repair.

## BrinAI integration points

- `PlanningAgent`
  - Uses focal/assertion insights to improve strategy and warnings.

- `UnifiedStepsAgent`
  - Uses focal/assertion insights directly in the generation prompt.

- `CorrectionAgent`
  - Uses focal/assertion/coverage insights to make repair attempts more surgical and less repetitive.

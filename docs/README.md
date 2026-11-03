# BrinAI — Final Version Documentation

The guides below document the final version of BrinAI, reviewed against the source on 2026-11-03. Start with the [root README](../README.md) for installation, CLI usage, dataset format, and project structure.

## Documentation Map

| Document | Purpose |
|----------|---------|
| [BrinAI.md](../BrinAI.md) | System design narrative: planning, generation, correction, retrieval, and memory |
| [PROJECT_STATUS.md](./PROJECT_STATUS.md) | Supported workflow, model configuration, entry points, and limitations |
| [ARCHITECTURE.md](./ARCHITECTURE.md) | Actual graph transitions, agent contracts, validation, state, and artifacts |
| [RAG.md](./RAG.md) | Redis setup, population, retrieval paths, context selection, and diagnostics |
| [EVAL.md](./EVAL.md) | Evaluation CLI, success definitions, graders, metrics, and reproducibility |
| [LITERATURE_TEST_TOOLS.md](./LITERATURE_TEST_TOOLS.md) | Registered agent tools and their research context |
| [REFERENCES.md](./REFERENCES.md) | Primary sources supporting the maintained design discussion |
| [CHANGES.md](./CHANGES.md) | Final documentation consolidation and implementation history |

## Reading Paths

- **Run the project:** root README → project status → RAG guide if using retrieved examples.
- **Understand the implementation:** BrinAI design narrative → architecture → agent tools.
- **Evaluate experiments:** evaluation guide → RAG diagnostics → saved results for the specific experiment.

## Scope and Evidence

The guides distinguish implemented behavior from research motivation and experimental results. Model registrations and code paths are not proof of endpoint availability, production readiness, or measured performance. Local datasets and generated outputs are excluded from Git.

Each technical guide links to the source that defines the final implementation's behavior. Research citations are collected in [REFERENCES.md](./REFERENCES.md). Numerical performance claims require an identified experiment and saved artifacts.

## Final Documentation Scope

This documentation covers the final implementation's delivered functionality, configuration, evaluation procedures, and known limits.

Superseded implementation summaries and draft architectures are available in Git history. [CHANGES.md](./CHANGES.md) records their removal from the final documentation set.

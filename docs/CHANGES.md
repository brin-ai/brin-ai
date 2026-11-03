# Changelog

## 2026-11-03 — Final Version Documentation

- Identified this implementation as the final version of BrinAI and aligned the documentation with its delivered capabilities and known limits.
- Translated the root README, documentation index, and `BrinAI.md` into English; consolidated the retained technical guides in English.
- Corrected the project tree and distinguished version-controlled files from local datasets and generated artifacts.
- Replaced duplicated architecture descriptions with the implemented four-node graph and three LLM agents. Removed unsupported replanning edges.
- Corrected RAG routing: generation uses semantic feature-group reranking; correction uses the basic semantic retriever. The 60/30/10 hybrid API is separate, and its keyword scorer uses a simplified IDF.
- Documented actual context thresholds, possible empty retrieval context, and the population script's currently unused `--force` argument.
- Corrected memory scope: the main CLI creates a pipeline per matrix entry, while the evaluation CLI reuses one per model. Documented artifact-path reuse and the limits of replay metadata.
- Corrected evaluation descriptions: dry runs still generate code, disabling the quality grader does not disable agent LLM calls, and `ReproductionGrader` is not registered by the evaluation CLI.
- Removed unsubstantiated speedups, token savings, production-readiness claims, fixed local success totals, and references to absent notebooks or test scripts.
- Consolidated and checked research links, including the SWE-agent year and version-specific paper titles. Removed unsupported quotations and claims that unrelated papers validate BrinAI's exact design choices.
- Removed seven superseded Markdown documents: `IMPLEMENTATION_COMPLETE.md`, `IMPLEMENTATION_SUMMARY.md`, `IMPLEMENTATION_TRAJECTORY.md`, `IMPLEMENTATION_RAG_SUMMARY.md`, `BrinAI  - V2.md`, `AI_ENGINEERING_AGENT_ARCHITECTURE.md`, and `GUIA_AGENTES_TOOLS_RAG.md`.
- Removed three superseded diagram exports: `brinai_arquitetura.png`, `brinai_arquitetura.svg`, and `brinai_fig6_9_fiel.svg`. Maintained diagrams now live with the relevant Markdown text.

This update changes documentation only. It does not change runtime behavior, rerun benchmarks, or certify external model/Docker/Redis integrations.

## Historical Implementation Notes

The dates below retain the earlier changelog's implementation history. They are not new validation results or a list of tagged releases. Use the current guides and source for active defaults.

### 2026-08-07 — Runtime Outcomes and Language Routing

- Cucumber passing summaries became authoritative over certain later supporting-container failures; failure patterns distinguish positive failure counts from `0 failed` or `0 undefined`.
- Baseline metrics were aligned with passing runtime evidence, including winning-agent and success-attempt reporting.
- Language routing began using the nearest build file and target-aware cache keys for monorepos.
- Project status and artifact documentation were updated.

### 2026-04-10 — Patch Selection, Replay, and Model Families

- Added local patch-candidate ranking and fault-localization metrics.
- Added replay manifests and evaluation-report metadata.
- Added model-family selection, family-tier filtering, and valid-coding-family benchmarks to the CLIs.
- Established the documentation update process for releases.

### 2026-04-08 — Retrieval Enhancements

- Added feature/scenario metadata and inferred-domain filtering to BDD chunks and Redis retrieval.
- Added feature-aware reranking and a separate hybrid semantic/keyword/metadata retrieval API.
- Integrated retrieval context with the pipeline.

### 2026-04-05 to 2026-04-06 — Configuration and Execution Support

- Added model configuration and explicit provider selection, including Gemini support.
- Added separate main-CLI LLM and Docker timeouts, executable-permission handling, syntax helpers, and step-code cleanup utilities.
- Added effectiveness/reproduction metrics and a standalone reproduction grader.
- Added trajectory saving and expanded execution metadata.

Earlier release checklists and local performance claims were removed because they did not provide reproducible evidence for the current implementation. The complete original text remains in Git history.

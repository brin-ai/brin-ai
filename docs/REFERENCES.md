# References

This bibliography covers the research and official documentation used by the maintained BrinAI guides. Titles and links were checked on 2026-11-03. Research results belong to the cited systems and datasets; they are not measurements of BrinAI.

## BDD and Step Definitions

- **Cucumber documentation:** [Step definitions](https://cucumber.io/docs/cucumber/step-definitions/). The framework contract connecting Gherkin expressions to executable code.
- **Cucumber documentation:** [Step organization](https://cucumber.io/docs/gherkin/step-organization/). Guidance on organizing and reusing step definitions.

## Agent Workflows

- **Yao et al. (2023):** [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). Tool-interaction workflow background; first preprint published in 2022.
- **Yang et al. (2024):** [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793). Related work on interfaces for software-engineering agents.
- **Hong et al. (2023 preprint):** [MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework](https://arxiv.org/abs/2308.00352). Related work on specialized roles and structured collaboration.

These works motivate architectural comparisons. They do not establish that BrinAI's particular agent split or retry policies improve performance.

## Retrieval and Embeddings

- **Lewis et al. (2020):** [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401). Background on conditioning generation on retrieved information.
- **Robertson and Zaragoza (2009):** [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf). Background for keyword relevance scoring; DOI `10.1561/1500000019`.
- **Malkov and Yashunin:** [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320). HNSW search background; preprint submitted in 2016 and revised in 2018.
- **Reimers and Gurevych (2019):** [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). Sentence-embedding methods.
- **Sentence Transformers model card:** [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The specific 384-dimensional embedding model configured in BrinAI. The Sentence-BERT paper is background, not the model card for this checkpoint.

BrinAI's retrieval weights, thresholds, and feature-group ranking are implementation choices documented in [RAG.md](./RAG.md). The sources above do not prescribe or validate those exact settings.

## Code Generation and Evaluation

- **Chen et al. (2021):** [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374). Functional evaluation of generated code and the pass@k estimator. See [EVAL.md](./EVAL.md) for BrinAI's success definition and trial lifecycle.

## Test Generation and Oracles

- **Tufano et al. (2020 preprint; revised 2021):** [Unit Test Case Generation with Transformers and Focal Context](https://arxiv.org/abs/2009.05617). Focal method context for test generation.
- **Chen et al. (2024):** [ChatUniTest: A Framework for LLM-Based Test Generation](https://arxiv.org/abs/2305.04764v2). Adaptive context and generation-validation-repair. The initial preprint appeared in 2023 under an earlier title.
- **Roychowdhury et al. (2025):** [Static Program Analysis Guided LLM Based Unit Test Generation](https://arxiv.org/abs/2503.05394). Concise source context derived from program analysis.
- **Dinella et al. (2022):** [TOGA: A Neural Method for Test Oracle Generation](https://arxiv.org/abs/2109.09262). Expected behavior and assertion/exception oracles; first preprint published in 2021.
- **Konstantinou, Degiovanni, and Papadakis (2026 revision):** [Can we find bugs using LLM-generated oracles?](https://arxiv.org/abs/2410.21136v2). Examines whether generated oracles capture intended or implemented behavior. The first preprint appeared in 2024 with a different title.
- **Gu et al. (2024 preprint; revised 2025):** [TestART: Improving LLM-based Unit Testing via Co-evolution of Automated Generation and Repair Iteration](https://arxiv.org/abs/2408.03095). Generation, repair, and coverage feedback for unit tests.

The connection between these studies and BrinAI's deterministic tools is a design analogy, described in [LITERATURE_TEST_TOOLS.md](./LITERATURE_TEST_TOOLS.md). Unit-test findings do not automatically transfer to BDD step generation.

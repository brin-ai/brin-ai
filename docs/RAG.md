# Retrieval-Augmented Generation

Reviewed against the source on 2026-11-03. RAG is optional and supplies reference examples to generation and correction. The main CLI's `--use-rag` option runs both `rag_off` and `rag_on` for each selected snapshot/model/correction-policy combination.

## Setup

Supply a local RAG dataset and evaluation snapshots. Dataset files are excluded from Git. Run these commands from the repository root after installing the project dependencies:

```bash
# Start the Redis Stack service from docker-compose.yml.
docker-compose up -d

# Build the index from a dataset you supply.
python -B scripts/populate_rag.py --dataset data/RAGDataset.jsonl

# Run the off/on comparison using the existing index.
mkdir -p output
python -B src/main.py data/sample.jsonl --use-rag --output output/agents_results.json

# Alternatively, request population before the comparison.
python -B src/main.py data/sample.jsonl --use-rag --rag-populate
```

`--rag-populate` uses `data/RAGDataset.jsonl`. To use a different population dataset, run `scripts/populate_rag.py --dataset ...` first. The main CLI checks Redis at `localhost:6379`; the manager's programmatic default is `redis://localhost:6379`.

The population script accepts `--force`, but the current implementation does not use that argument to clear or recreate the index. Do not treat it as an index-reset command.

## Population Path

[populate_rag.py](../scripts/populate_rag.py) performs these steps:

1. Load entries using `RAGDatasetLoader` from [rag_system.py](../src/rag/rag_system.py).
2. Extract BDD step chunks using [BDDStepChunker](../src/rag/bdd_chunker.py), including language, source, feature/scenario, and inferred-domain metadata.
3. Encode each chunk's searchable text using [EmbeddingGenerator](../src/rag/embeddings.py).
4. Store the chunks and vectors through [RedisVectorStore](../src/rag/vector_store.py).

The default embedding model is `all-MiniLM-L6-v2`, with 384-dimensional vectors. Redis uses an HNSW index named `brin_ai_rag_index` and cosine distance. The index dimensions must match the embedding model.

`SemanticCodeChunker` also exists in `rag_system.py`, but the current population script uses `BDDStepChunker`. Its extraction relies on language-specific patterns rather than a complete parser for every supported framework.

## Retrieval Paths

| Path | Called by | Behavior |
|------|-----------|----------|
| `HybridBDDRetriever.retrieve_feature_aware()` | RAGManager's generation path | Semantic candidates, language/domain filtering, and feature-group reranking |
| `RAGRetriever.retrieve_for_error_correction()` | RAGManager's correction path | Semantic retrieval using error and current-code context |
| `HybridBDDRetriever.retrieve()` | Additional retrieval API | Semantic, BM25-style keyword, and metadata scoring |

### Generation

The manager infers a domain from the feature text when none is supplied. Domains include `ui`, `api`, `db`, `cli`, and `general`.

The feature-aware method embeds the input feature and searches stored step chunks. It retrieves five times its requested result count, groups the candidates by `feature_name`, and computes:

```text
feature_score = mean of up to the three highest semantic scores in that group
combined_score = 0.70 * step_semantic_score + 0.30 * feature_score
```

The manager requests at least 12 results before context assembly, even though its public `top_k` default is 5. The feature grouping currently uses the feature name alone; it is not a separately embedded feature index or a repository-qualified grouping key.

### Additional Hybrid Scoring

The separate `retrieve()` method reranks semantic candidates using:

```text
hybrid_score = 0.60 * semantic_score + 0.30 * keyword_score + 0.10 * metadata_score
```

Its `BM25Scorer` uses a fixed IDF value of 1.0 rather than corpus-wide inverse-document frequencies. The generation route above does not call this method, so 60/30/10 is not the default runtime generation formula.

These weights are implementation defaults. No calibration experiment is supplied here to establish their optimality.

### Correction

Correction uses the basic semantic retriever, with a default request of three examples. It does not use feature-aware reranking. Planning does not directly receive RAG examples in the current pipeline.

## Context Assembly

[RAGContextBuilder](../src/rag/context_builder.py) filters retrieved chunks by language and type, groups generation examples by repository and feature/scenario, and formats code with available Gherkin context.

| Setting | Default |
|---------|---------|
| Context character budget | 2,600 |
| Maximum normal example groups | 2 |
| Normal similarity threshold | 0.55 |
| Low-confidence threshold | 0.30 |

When no normal example qualifies, the generation builder can emit one low-confidence example labeled as a structural reference. Below that tier it returns empty context. These scores are retrieval heuristics, not probabilities of correctness.

## Inspecting Actual RAG Use

The main CLI writes `*_rag_debug.json`; individual results and attempt metadata also contain RAG debug records. Inspect the retrieval status, request, retrieved examples and scores, selected examples, and final agent context. Initialization failure, an empty index, or filtering can leave the agent without useful examples even when the run was requested with RAG enabled.

Useful local checks:

```bash
docker-compose ps
docker-compose logs redis
docker exec brin-ai-redis-rag redis-cli FT.INFO brin_ai_rag_index
```

Repository semantic search is a separate in-memory tool over the target snapshot. It does not use the external Redis corpus and can remain available in `rag_off` runs.

## Evaluation Scope

Compare modes using the same snapshots, model settings, and budgets, and retain debug artifacts to distinguish requested RAG from actual context injection. Establish corpus/evaluation separation yourself: the Redis query filters language and domain but does not exclude the current repository or snapshot.

Passing runtime tests and static similarity scores measure different things. This guide makes no general claim that RAG increases BrinAI's success rate. See [EVAL.md](./EVAL.md) for measurements and [REFERENCES.md](./REFERENCES.md#retrieval-and-embeddings) for background.

Relevant tests: [domain filtering](../tests/test_domain_filtering.py) and [context assembly](../tests/test_rag_context_builder.py).

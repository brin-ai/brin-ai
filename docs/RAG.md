# 🧠 Sistema RAG - Retrieval-Augmented Generation

> Estado atual em 2026-08-07: o RAG é opcional. Quando `--use-rag` é usado na CLI principal, o BrinAI executa a matriz `rag_off` + `rag_on` para cada snapshot/modelo. Veja também [PROJECT_STATUS.md](./PROJECT_STATUS.md).

## 📋 Visão Geral

O BrinAI inclui um sistema RAG (Retrieval-Augmented Generation) **avançado** com **hybrid search**, **feature-aware retrieval** e **domain filtering** que permite aos agentes aprender com exemplos reais de código antes de gerar step definitions.

### ✨ Benefícios

- **Qualidade**: Código gerado baseado em exemplos reais e testados
- **Consistência**: Mantém padrões observados em projetos similares
- **Precisão**: Bibliotecas e estruturas corretas para cada linguagem
- **Contextualização**: Feature-aware retrieval considera contexto completo da feature
- **Domain Filtering**: Filtra chunks por domínio (UI/API/DB/CLI) automaticamente
- **Hybrid Search**: Combina semantic search (60%) + BM25 (30%) + metadata (10%)
- **Comparabilidade**: `rag_off` vs `rag_on` no CSV de métricas

### 🆕 Melhorias Implementadas (Phases 1-3)

| Phase | Feature | Status | Benefício |
|-------|---------|--------|-----------|
| **Phase 1** | Feature Context Enrichment | ✅ Completo | Adiciona `feature_name`, `scenario_name`, `feature_text`, `domain` aos chunks |
| **Phase 2** | Domain Filtering | ✅ Completo | Filtra chunks por domínio (ui/api/db/cli) durante retrieval |
| **Phase 3** | Hybrid + Feature-Aware Search | ✅ Completo | Busca hierárquica (features → steps) + hybrid scoring |

---

## 🏗️ Arquitetura (Phase 3: Hybrid + Feature-Aware)

```
┌─────────────────────────────────────────────────────────────────┐
│                    BrinAI RAG Pipeline (Phase 3)                │
└─────────────────────────────────────────────────────────────────┘

Input: Feature Content + Language
         │
         ▼
┌─────────────────────┐
│  Domain Detection   │  Auto-detect: ui/api/db/cli/general
│  (Automatic)        │  Based on keywords in feature content
└────────┬────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│               HybridBDDRetriever.retrieve_feature_aware()        │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  STAGE 1: Feature-Level Retrieval (Coarse-Grained)       │  │
│  │  ─────────────────────────────────────────────────────    │  │
│  │  • Embed feature_text (full feature content)             │  │
│  │  • Search similar features in vector store               │  │
│  │  • Apply domain filter (e.g., domain=ui)                 │  │
│  │  • Over-retrieve: top_k × 5 chunks                       │  │
│  │  • Group by feature_name                                 │  │
│  │  ──────────────────────────────────────────────────────  │  │
│  │  Result: List[feature_name] with avg similarity scores   │  │
│  └───────────────────────────────────────────────────────────┘  │
│         │                                                        │
│         ▼                                                        │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  STAGE 2: Step-Level Re-Ranking (Fine-Grained)           │  │
│  │  ─────────────────────────────────────────────────────    │  │
│  │  For each chunk in over-retrieved results:               │  │
│  │    • Step similarity score (from vector search)          │  │
│  │    • Feature similarity score (from Stage 1)             │  │
│  │    • Combined score = 70% step + 30% feature             │  │
│  │  ──────────────────────────────────────────────────────  │  │
│  │  Result: Top-k chunks sorted by combined score           │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────┐
│  Hybrid Scoring     │  • Semantic (60%): Embeddings similarity
│  (BM25 + Semantic)  │  • BM25 (30%): Keyword matching
│                     │  • Metadata (10%): Language/type boost
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Context Builder    │  Formats examples for LLMs with metadata
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Agents (LLMs)      │  PlanningAgent, StepsAgent, CorrectionAgent
└─────────────────────┘
```

### 🔑 Key Components:

1. **BDDStepChunker** (Phase 1): Enriquece chunks com feature context
2. **DomainInference** (Phase 2): Classifica features por domínio
3. **HybridBDDRetriever** (Phase 3): Hybrid search + feature-aware retrieval
4. **RAGManager**: Orquestra todo o pipeline com auto-domain detection

---

## 📚 Componentes

### 1. RAGDatasetLoader

Carrega `data/RAGDataset.jsonl` com suporte multi-linguagem.

```python
from src.rag import RAGDatasetLoader

loader = RAGDatasetLoader("data/RAGDataset.jsonl")
entries = loader.load(languages=["ruby", "nodejs"])  # Filtra por linguagem

stats = loader.get_stats()
# Checkout atual:
# {"total_entries": 2181, "by_language": {"ruby": 138, "nodejs": 347, "java": 1696}}
```

### 2. SemanticCodeChunker

Divide código em chunks semânticos usando separadores hierárquicos.

**Baseado em:**
- LangChain `RecursiveCharacterTextSplitter`
- Separadores específicos por linguagem

**Características:**
- Ruby: `\nclass `, `\ndef `, `\nGiven(`, ...
- Node.js: `\nfunction `, `\nexport `, `\nGiven(`, ...
- Java: `\npublic class `, `\n@Given(`, ...

```python
from src.rag import SemanticCodeChunker

chunker = SemanticCodeChunker(
    chunk_size=1000,      # Tamanho alvo
    chunk_overlap=200,    # Overlap entre chunks
    min_chunk_size=50,    # Mínimo para considerar válido
)

chunks = chunker.chunk_entry(entry)
# Retorna List[CodeChunk] com tipos: feature, step_definition, system_code
```

### 3. EmbeddingGenerator

Gera embeddings usando `sentence-transformers`.

**Modelo:** `all-MiniLM-L6-v2`
- Dimensões: 384
- Tamanho: ~80MB
- Velocidade: ~2800 sentences/sec (CPU), ~14000 sentences/sec (GPU)
- MTEB Score: 56.26

```python
from src.rag import EmbeddingGenerator

embedding_gen = EmbeddingGenerator()
embeddings = embedding_gen.encode(texts, normalize=True)
# Retorna np.ndarray (n_texts, 384)
```

### 4. RedisVectorStore

Armazenamento vetorial usando Redis Stack com RediSearch.

**Características:**
- HNSW index (~O(log n) search)
- Filtros por linguagem e tipo
- Persistência automática
- Métrica: COSINE similarity

```python
from src.rag import RedisVectorStore

vector_store = RedisVectorStore(
    redis_url="redis://localhost:6379",
    embedding_dim=384,
)

# Cria índice
vector_store.create_index()

# Adiciona chunks
vector_store.add_chunks(chunks_with_embeddings)

# Busca
results = vector_store.search(
    query_embedding=query_emb,
    top_k=5,
    language="ruby",
)
```

### 5. RAGRetriever

Interface de alto nível para retrieval.

```python
from src.rag import RAGRetriever

retriever = RAGRetriever(
    vector_store=vector_store,
    embedding_generator=embedding_gen,
)

# Para geração de steps
result = retriever.retrieve_for_step_generation(
    feature_content=feature_text,
    language="ruby",
    top_k=5,
)

# Para correção de erros
result = retriever.retrieve_for_error_correction(
    error_message=error_log,
    current_code=code,
    language="ruby",
)
```

### 6. RAGContextBuilder

Formata resultados em contexto para LLMs.

```python
from src.rag import RAGContextBuilder

builder = RAGContextBuilder(max_examples=2, max_context_chars=2600, min_similarity=0.55)
context = builder.build_for_step_generation(result, feature_content)
```

**Output:**
```
# 📚 Exemplos Similares Recuperados (RAG):
# Use estes exemplos como referência para gerar código de qualidade.

## Exemplo 1 (similaridade: 0.87) - 404-room-not-found/r-squared-app
```ruby
Given("I am on home page") do
   visit ('/home')
end

When("I click on Add Room") do
  visit ('/add')
end
```

## Exemplo 2 (similaridade: 0.82) - ...
```

### 7. RAGManager

Gerenciador centralizado do sistema RAG.

```python
from src.rag.rag_manager import RAGManager

rag = RAGManager(enabled=True)
rag.initialize()

# Obtém contexto para geração
context = rag.get_context_for_step_generation(feature_content, language="ruby")

# Obtém contexto para correção
context = rag.get_context_for_correction(error, code, language="ruby")
```

---

## 🚀 Configuração e Uso

### Passo 1: Iniciar Redis Stack

```bash
# Inicia Redis (persiste entre execuções)
docker-compose up -d redis

# Verifica se está rodando
docker ps | grep brin-ai-redis-rag
```

### Passo 2: Popular o RAG

```bash
# Popula com todos os dados
python scripts/populate_rag.py --dataset data/RAGDataset.jsonl

# Força repopulação quando necessário
python scripts/populate_rag.py --dataset data/RAGDataset.jsonl --force
```

**Output esperado:**
```
🚀 POPULANDO SISTEMA RAG
═══════════════════════════════════════════════════════════════════

📚 Carregando dataset...
   Total entries: 2181
   Por linguagem: {'ruby': 138, 'nodejs': 347, 'java': 1696}

✂️  Criando chunks semânticos...
✅ <N> chunks criados
   Por linguagem: {...}

🔮 Gerando embeddings...
✅ <N> embeddings gerados
   Dimensão: 384

💾 Populando Redis Vector Store...
✅ <N> chunks adicionados ao Redis

📊 Estatísticas Finais:
   Índice: brin_ai_rag_index
   Documentos: <N>

✅ SISTEMA RAG PRONTO!
```

### Passo 3: Executar com RAG

```bash
# Modo baseline (sem RAG)
python -B src/main.py data/sample.jsonl

# Matriz RAG off/on
python -B src/main.py data/sample.jsonl --use-rag

# Matriz RAG off/on populando Redis antes
python -B src/main.py data/sample.jsonl --use-rag --rag-populate
```

---

## 📊 Baseline vs RAG

O sistema executa automaticamente 2x por modelo quando `--use-rag`: uma execução `rag_off` e outra `rag_on`. A comparação fica no JSON principal e no CSV `*_metrics.csv`, por meio dos campos `rag_enabled` e `rag_mode`.

### Estrutura de Trajetórias

```
output/trajectories/
└── <model>/
    └── <repo>/<scenario>/<run_id>/
        ├── attempt_01_generation.<ext>
        ├── attempt_02_correction.<ext>
        ├── metadata.json
        └── tool_trace.json
```

O `run_id` e o `metadata.json` indicam `rag_mode` (`rag_off` ou `rag_on`).

### Metadata

Cada `metadata.json` inclui:
```json
{
  "rag_enabled": true,
  "rag_stats": {
    "chunks_retrieved": 5,
    "top_similarity": 0.87,
    "context_chars": 2450
  },
  "success": true,
  "attempts": 1,
  "cucumber_metrics": {...}
}
```

---

## 🔬 Avaliação e Métricas

### Métricas Automáticas

1. **Taxa de Sucesso:**
   - Baseline: X%
   - RAG: Y%
   - Ganho: (Y-X)%

2. **Tentativas Médias:**
   - Baseline: N tentativas
   - RAG: M tentativas
   - Redução: (N-M) tentativas

3. **Qualidade de Código:**
   - Similaridade com código original
   - Número de correções necessárias
   - Complexidade ciclomática

### Avaliação Atual

Use `output/agents_results_metrics.csv`, `output/agents_results_summary.json` e `notebooks/agents_results_metrics_analysis.ipynb`. No CSV local atual, `rag_off` tem 12/51 sucessos funcionais e `rag_on` tem 20/51.

---

## 📖 Referências Científicas

### RAG (Retrieval-Augmented Generation)
- Lewis et al. (2020) - ["Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"](https://arxiv.org/abs/2005.11401)

### Embeddings
- Reimers & Gurevych (2019) - ["Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"](https://arxiv.org/abs/1908.10084)

### Chunking
- Gao et al. (2023) - ["Precise Zero-Shot Dense Retrieval without Relevance Labels"](https://arxiv.org/abs/2212.10496)

### Vector Search
- Malkov & Yashunin (2018) - ["Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs"](https://arxiv.org/abs/1603.09320)

---

## ⚙️ Configuração Avançada

### Variáveis de Ambiente

```bash
# O RAG é habilitado por flag da CLI:
python -B src/main.py data/sample.jsonl --use-rag

# Redis default:
redis://localhost:6379
```

### Tunning de Parâmetros

```python
# Chunking atual
chunker = BDDStepChunker()  # 1 step definition = 1 unidade semântica

# Retrieval
retriever = HybridBDDRetriever(
    semantic_weight=0.6,
    keyword_weight=0.3,
    metadata_weight=0.1,
)

# Context
builder = RAGContextBuilder(
    max_examples=2,
    max_context_chars=2600,
    min_similarity=0.55,
)
```

---

## 🐛 Troubleshooting

### Redis não conecta

```bash
# Verifica se Redis está rodando
docker ps | grep redis

# Reinicia Redis
docker-compose restart redis

# Logs
docker logs brin-ai-redis-rag
```

### Índice vazio

```bash
# Repopula
python scripts/populate_rag.py --dataset data/RAGDataset.jsonl --force

# Verifica stats
redis-cli
> FT.INFO brin_ai_rag_index
```

### sentence-transformers lento

```bash
# Instala CUDA (se GPU disponível)
pip install torch --index-url https://download.pytorch.org/whl/cu118

# Ou força CPU (mais lento mas funciona)
export SENTENCE_TRANSFORMERS_DEVICE=cpu
```

---

## 🚀 Evolução do Sistema RAG (Phases 1-3)

### 📅 Timeline de Implementação

| Phase | Implementação | Status | Base atual |
|-------|--------------|--------|-----------------|
| **Phase 1** | Feature Context Enrichment | ✅ 2026-04-07 | Dataset local com 2181 entries |
| **Phase 2** | Domain Filtering | ✅ 2026-04-08 | Dataset local com 2181 entries |
| **Phase 3** | Hybrid + Feature-Aware Retrieval | ✅ 2026-04-08 | Índice Redis depende da última população |

---

### 📦 Phase 1: Feature Context Enrichment

**Objetivo**: Enriquecer chunks com contexto completo da feature.

#### Mudanças:
- ✅ **BDDStepChunker**: Adiciona `feature_name`, `scenario_name`, `feature_text`, `domain`
- ✅ **Redis Schema**: 6 → 10 fields
- ✅ **Dataset**: população gerada a partir de `data/RAGDataset.jsonl` (2181 entries no checkout atual)
- ✅ **Distribuição**: UI 80.1%, API 12.4%, DB 3.4%, CLI 1.6%, General 2.5%

---

### 🎯 Phase 2: Domain Filtering

**Objetivo**: Filtrar chunks por domínio (UI/API/DB/CLI).

#### Mudanças:
- ✅ **DomainInference**: Classificação automática por keywords
- ✅ **Pipeline**: Auto-detecção antes do RAG
- ✅ **VectorStore**: Filtro `@domain:{ui}` no RediSearch

#### Validação:
```python
# UI query → domain=ui → 5 chunks (100% UI, scores: 0.71)
# API query → domain=api → 5 chunks (100% API, scores: 0.39)
```

---

### 🔬 Phase 3: Hybrid Search + Feature-Aware Retrieval

**Objetivo**: Combinar semantic + keyword search com retrieval hierárquico.

#### Mudanças:

**1. Hybrid Scoring**:
- Semantic: 60% (embeddings)
- BM25: 30% (keywords)
- Metadata: 10% (language boost)

**2. Feature-Aware Retrieval** (`retrieve_feature_aware()`):
- **Stage 1**: Find similar features (coarse-grained)
  - Embed `feature_content` → search `feature_text`
  - Over-retrieve `top_k × 5`
  - Group by `feature_name`
- **Stage 2**: Re-rank steps (fine-grained)
  - Combined score = `70% step + 30% feature`
  - Return top-k chunks

**3. RAGManager Integration**:
```python
# Auto-detect domain
if domain is None:
    domain = infer_domain_from_text(feature_content)

# Use feature-aware retrieval
retrieval_result = hybrid_retriever.retrieve_feature_aware(
    feature_content, language, domain, top_k
)
```

#### Testes:
- ✅ UI feature → domain='ui' → 5 chunks from 5 features
- ✅ API feature → domain='api' → 5 chunks from 3 features  
- ✅ DB feature → domain='db' → 5 chunks from 4 features

---

### 📊 Comparação: Baseline vs Phase 3

| Aspecto | Baseline | Phase 3 |
|---------|----------|---------|
| **Chunk Fields** | 6 campos | 10 campos (+feature context) |
| **Search Type** | Semantic only | Hybrid (60% sem + 30% BM25 + 10% meta) |
| **Retrieval** | Direct matching | Hierarchical (features → steps) |
| **Domain Filter** | ❌ No | ✅ Auto-detected |
| **Scoring** | Single-level | Two-level (30% feat + 70% step) |

---

### 🔧 Arquivos Modificados

| Arquivo | Phase | LOC |
|---------|-------|-----|
| `src/rag/bdd_chunker.py` | 1 | ~80 |
| `src/rag/vector_store.py` | 1,2 | ~50 |
| `src/rag/domain_inference.py` | 1,2 | ~150 |
| `src/rag/hybrid_retriever.py` | 2,3 | ~120 |
| `src/rag/rag_manager.py` | 2,3 | ~30 |
| `src/core/pipeline.py` | 2 | ~10 |
| **Total** | | **~440** |

---

### 🎓 Referências Científicas

- **Lewis et al. (2020)** - RAG: Retrieval-Augmented Generation
- **Izacard & Grave (2021)** - Hierarchical retrieval (document → passage)
- **Robertson & Zaragoza (2009)** - BM25 for keyword matching
- **Karpukhin et al. (2020)** - Dense Passage Retrieval (DPR)

---

## ✅ Status

**Sistema Base (v1.0):**
- [x] Docker Compose configurado
- [x] Dataset Loader multi-linguagem
- [x] Chunking semântico
- [x] Embeddings (sentence-transformers)
- [x] Redis Vector Store (HNSW)
- [x] Context Builder
- [x] RAG Manager

**Phase 1 (Feature Context):**
- [x] BDDStepChunker enriquecido
- [x] Redis schema (10 fields)
- [x] Dataset populável a partir de `data/RAGDataset.jsonl` (2181 entries)

**Phase 2 (Domain Filtering):**
- [x] DomainInference implementado
- [x] Pipeline auto-detection
- [x] VectorStore filtering
- [x] Testes validados

**Phase 3 (Hybrid + Feature-Aware):**
- [x] HybridRetriever enhanced
- [x] retrieve_feature_aware() implementado
- [x] RAGManager integration
- [x] Auto-domain detection
- [x] Testes manuais
- [x] End-to-end eval local disponível em `output/agents_results_metrics.csv`

---

**Última atualização:** 2026-08-07  
**Versão:** RAG híbrido opcional com matriz `rag_off`/`rag_on`  
**Status:** Implementação completa com avaliação local disponível

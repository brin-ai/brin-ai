# 🧠 Sistema RAG - Retrieval-Augmented Generation

## 📋 Visão Geral

O BrinAI agora inclui um sistema RAG (Retrieval-Augmented Generation) completo que permite aos agentes aprender com exemplos reais de código antes de gerar step definitions.

### ✨ Benefícios

- **Qualidade**: Código gerado baseado em exemplos reais e testados
- **Consistência**: Mantém padrões observados em projetos similares
- **Precisão**: Bibliotecas e estruturas corretas para cada linguagem
- **Comparabilidade**: Baseline vs RAG para métricas científicas

---

## 🏗️ Arquitetura

```
┌─────────────────┐
│  RAGDataset     │  164KB, ~200 entries (Ruby, Node.js, Java)
│  .jsonl         │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Dataset        │  Carrega e valida entries
│  Loader         │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Semantic       │  Divide código em chunks semânticos
│  Chunker        │  (métodos, funções, features)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Embedding      │  sentence-transformers (all-MiniLM-L6-v2)
│  Generator      │  384 dims, rápido, eficiente
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Redis Stack    │  Vector store com HNSW index
│  Vector Store   │  Busca ~O(log n), filtros por linguagem
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  RAG Retriever  │  Semantic search, top-k retrieval
│                 │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Context        │  Formata exemplos para LLMs
│  Builder        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Agentes        │  PlanningAgent, StepsAgent, CorrectionAgent
│  (LLMs)         │  usam contexto RAG enriquecido
└─────────────────┘
```

---

## 📚 Componentes

### 1. RAGDatasetLoader

Carrega `data/RAGDataset.jsonl` com suporte multi-linguagem.

```python
from src.rag import RAGDatasetLoader

loader = RAGDatasetLoader("data/RAGDataset.jsonl")
entries = loader.load(languages=["ruby", "nodejs"])  # Filtra por linguagem

stats = loader.get_stats()
# {"total_entries": 200, "by_language": {"ruby": 80, "nodejs": 70, "java": 50}}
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

builder = RAGContextBuilder(max_examples=5)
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
python scripts/populate_rag.py

# Recriar índice do zero
python scripts/populate_rag.py --recreate

# Apenas Ruby e Node.js
python scripts/populate_rag.py --languages ruby nodejs
```

**Output esperado:**
```
🚀 POPULANDO SISTEMA RAG
═══════════════════════════════════════════════════════════════════

📚 Carregando dataset...
   Total entries: 200
   Por linguagem: {'ruby': 80, 'nodejs': 70, 'java': 50}

✂️  Criando chunks semânticos...
✅ 1250 chunks criados
   Por linguagem: {'ruby': 500, 'nodejs': 450, 'java': 300}
   Por tipo: {'feature': 200, 'step_definition': 600, 'system_code': 450}

🔮 Gerando embeddings...
✅ 1250 embeddings gerados
   Dimensão: 384

💾 Populando Redis Vector Store...
✅ 1250 chunks adicionados ao Redis

📊 Estatísticas Finais:
   Índice: brin_ai_rag_index
   Documentos: 1250
   Tamanho: 15.2 MB

✅ SISTEMA RAG PRONTO!
```

### Passo 3: Executar com RAG

```bash
# Modo baseline (sem RAG)
python src/main.py --input data/snapshots.json --no-rag

# Modo RAG (com RAG)
python src/main.py --input data/snapshots.json --use-rag

# Comparação completa (ambos)
python src/main.py --input data/snapshots.json --compare-rag
```

---

## 📊 Baseline vs RAG

O sistema executa automaticamente 2x por modelo quando `--compare-rag`:

### Estrutura de Trajetórias

```
output/trajectories/
├── baseline/                    # Sem RAG
│   └── qwen2.5-coder_7b/
│       └── repo/scenario/
│           ├── attempt_01_generation.rb
│           └── metadata.json
│
└── rag/                        # Com RAG
    └── qwen2.5-coder_7b/
        └── repo/scenario/
            ├── attempt_01_generation.rb
            ├── rag_context.txt         # Contexto RAG usado
            └── metadata.json
```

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

### Script de Avaliação

```bash
python scripts/evaluate_rag.py \
    --baseline-path output/trajectories/baseline \
    --rag-path output/trajectories/rag \
    --output eval_results.json
```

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
# .env
RAG_ENABLED=true
RAG_REDIS_URL=redis://localhost:6379
RAG_EMBEDDING_MODEL=all-MiniLM-L6-v2
RAG_TOP_K=5
RAG_CHUNK_SIZE=1000
RAG_MAX_CONTEXT_CHARS=4000
```

### Tunning de Parâmetros

```python
# Chunking
chunker = SemanticCodeChunker(
    chunk_size=1500,       # Chunks maiores = mais contexto
    chunk_overlap=300,     # Mais overlap = menos perda
    min_chunk_size=100,    # Filtro de qualidade
)

# Retrieval
retriever = RAGRetriever(
    default_top_k=10,      # Mais exemplos = mais contexto (mas mais lento)
)

# Context
builder = RAGContextBuilder(
    max_examples=7,        # Limite de exemplos
    max_context_chars=6000,  # Limite de chars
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
python scripts/populate_rag.py --recreate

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

## ✅ Status

- [x] Docker Compose configurado (restart: unless-stopped)
- [x] Dataset Loader multi-linguagem
- [x] Chunking semântico por linguagem
- [x] Embeddings com sentence-transformers
- [x] Redis Vector Store com HNSW
- [x] Retriever com filtros
- [x] Context Builder para LLMs
- [x] RAG Manager
- [ ] Integração nos agentes (em progresso)
- [ ] Baseline vs RAG comparison
- [ ] Trajectory tracking com RAG flag
- [ ] Sistema de avaliação
- [ ] Documentação completa

---

**Data:** 2026-04-07  
**Versão:** 3.0  
**Status:** 🚧 Em construção (core completo, integração em progresso)

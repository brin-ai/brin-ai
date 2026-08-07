# Changelog - Melhorias BrinAI

## [Unreleased] - 2026-08-07

### Estado Atual da Documentação
- Novo `docs/PROJECT_STATUS.md` como snapshot operacional do projeto, cobrindo pipeline atual, providers, CLI, RAG, artefatos locais, métricas e testes
- `README.md` e `docs/README.md` atualizados para refletir o catálogo ativo OpenRouter, as flags atuais da CLI, os outputs gerados e a política de documentos históricos
- Links para documentos de release ausentes foram removidos do índice central

### Cucumber como Fonte de Verdade Funcional
- Novo helper `cucumber_metrics_passed()` em `src/utils/cucumber_parser.py`
- `tests_passed()` agora confia em summaries Cucumber verdes antes de penalizar encerramento posterior de containers auxiliares com código não-zero
- Regexes de falha/undefined agora exigem contagens positivas, evitando que `0 failed` ou `0 undefined` sejam lidos como falha
- `src/core/pipeline.py` promove `result["success"]` quando a melhor tentativa observável tem metrics Cucumber verdes

### Métricas Baseline Mais Fiéis ao Runtime
- `src/eval/baseline_metrics.py` trata metrics Cucumber verdes como sucesso funcional mesmo quando o status legado da tentativa ficou defasado
- Hard checks estáticos de step coverage/ecossistema deixam de rebaixar runs que passaram funcionalmente no Cucumber
- `winning_agent`, `success_attempt` e `eval_verdict` passam a considerar tentativas verdes por metrics, não só `passed=True`

### Roteamento de Linguagem em Monorepos
- `src/core/language_router.py` agora procura o build file mais próximo do `target_file`, subindo até a raiz do snapshot
- O cache do router passou a incluir o arquivo alvo, evitando reaproveitar contexto de build entre subprojetos diferentes com a mesma extensão
- Novos testes cobrem nested Java project dentro de raiz Node.js e escopo correto de cache

### Artefatos e Análise Local
- `output/agents_results_metrics.csv` atual contém 102 execuções no formato baseline + extras agenticos
- Resultado agregado local: 32/102 sucessos funcionais; `rag_on` 20/51; `rag_off` 12/51
- Novo notebook local `notebooks/agents_results_metrics_analysis.ipynb` e figuras em `notebooks/figures/`
- `.gitignore` agora ignora `notebooks/figures/*`

## [Unreleased] - 2026-04-10

### Patch Reranking And Localization Metrics
- Novo módulo `src/core/patch_reranker.py` para ranquear candidatos de patch com sinais explicáveis antes do Docker
- `src/core/pipeline.py` agora gera múltiplos candidatos (`search_replace`, `json_diff`, `full_regeneration`), seleciona o melhor por score local e registra `patch_ranking` em cada tentativa
- `patch_metrics` passa a incluir métricas agregadas de seleção/localização, como cobertura total do candidato escolhido e acerto por linha/radius

### Benchmark Replay Metadata
- `src/core/pipeline.py` agora inclui um manifesto `replay` no resultado final e em cada tentativa com paths determinísticos para trajetórias, metadata e logs
- `src/core/trajectory_saver.py` ganhou helpers para construir manifests de replay e passou a listar tentativas Python (`.py`) corretamente
- `src/eval/reporter.py` e `src/eval_runner.py` agora exportam metadados de replay/reprodutibilidade no JSON da suite

### Documentation Process
- `README.md` agora explicita que toda release relevante deve atualizar a documentação
- `docs/README.md` agora define a política de releases e aponta `docs/CHANGES.md` como fonte canônica do histórico
- A disciplina de release notes passa a fazer parte do processo padrão do projeto

### Model Family Benchmarking
- `src/core/model_config.py` agora expõe seleção por família com `get_models_by_family()`
- Novo helper `get_models_for_valid_coder_families()` para benchmarks homogêneos por famílias coder válidas
- Novo helper `resolve_model_selection()` para centralizar a lógica de seleção de modelos
- `src/main.py` agora suporta `--model-family`, `--family-tier` e `--benchmark-valid-coder-families`
- `src/eval_runner.py` agora suporta a mesma semântica de seleção e pode salvar resultado combinado ao avaliar múltiplos modelos
- `README.md` atualizado com exemplos de uso para famílias e benchmark de famílias

---

## [4.0.0] - 2026-04-08 - Phase 3: Hybrid Search + Feature-Aware Retrieval

### 🚀 Melhorias RAG (Phases 1-3 Completas)

#### ✨ Phase 3: Hybrid + Feature-Aware Retrieval
- **HybridBDDRetriever** enhanced:
  - ✅ Novo método `retrieve_feature_aware()` com busca hierárquica
  - ✅ Stage 1: Find similar features (coarse-grained)
  - ✅ Stage 2: Re-rank steps (fine-grained) 
  - ✅ Combined scoring: 70% step + 30% feature similarity
  - ✅ Over-retrieval (5x) para melhor re-ranking
- **RAGManager** integration:
  - ✅ Auto-detecção de domain usando `infer_domain_from_text()`
  - ✅ Usa `retrieve_feature_aware()` ao invés de retrieval simples
  - ✅ Logs melhorados mostrando domains e features únicas
- **Hybrid scoring**:
  - Semantic: 60%, BM25: 30%, Metadata: 10%

#### 📦 Phase 1: Feature Context (2026-04-07)
- BDDStepChunker: `feature_name`, `scenario_name`, `feature_text`, `domain`
- Redis schema: 6 → 10 fields
- Dataset: 7,240 chunks re-populated naquele índice histórico; dataset local atual tem 2181 entries

#### 🎯 Phase 2: Domain Filtering (2026-04-08)
- DomainInference: Classificação automática (ui/api/db/cli/general)
- Pipeline: Auto-detecção de domain
- VectorStore: Filtro `@domain:{ui}` no RediSearch

### 📊 Resultados
- ✅ UI feature → domain='ui' → 5 chunks (100% UI)
- ✅ API feature → domain='api' → 5 chunks (100% API)
- ✅ Hierarchical retrieval funcionando

### 🔧 Arquivos Modificados (~440 LOC)
- `src/rag/bdd_chunker.py`, `vector_store.py`, `domain_inference.py` (novo)
- `src/rag/hybrid_retriever.py`, `rag_manager.py`
- `src/core/pipeline.py`

### 📝 Documentação
- ✅ `docs/RAG.md` v4.0 com seção completa Phases 1-3
- ✅ `README.md` atualizado

---

## [Unreleased] - 2026-04-05/06

### Adicionado
- **Sistema de Configuração de Modelos** (`src/core/model_config.py`)
  - Suporte a múltiplos modelos: Small (7b), Medium (14b), Large (30b+), Gemini
  - CLI flags: `--model`, `--model-size`
  - Helper `create_llm()` para instanciação de modelos

- **Sistema de Timeouts Granular** (`src/utils/timeout.py`)
  - Timeout separado para LLM (`--llm-timeout`, default: 300s)
  - Timeout separado para Docker (`--docker-timeout`, default: 600s)
  - Context manager `timeout_context()` multiplataforma

- **Sistema de Permissões** (`src/core/permissions.py`)
  - Correção automática de permissões (chmod) antes do Docker
  - Stage 1 (Host): gradlew, mvnw, *.sh, scripts/*.js, lib/*.js
  - Stage 2 (Container): permissões dentro de containers

- **Métricas de Efetividade** (`src/core/effectiveness.py`, `src/utils/syntax_validators.py`)
  - 3 dimensões: Compilation, Execution, Reproduction
  - Validadores de sintaxe por linguagem (JS/TS, Python, Java, Ruby)
  - Métricas de reprodução com precision/recall/F1

- **ReproductionGrader** (`src/eval/graders/reproduction.py`)
  - Novo grader para sistema de avaliação
  - Compara código gerado com baseline original
  - Threshold: F1 >= 0.5

- **Limpeza de Step Definitions** (`src/utils/step_cleaner.py`)
  - Remove comentários, debug statements, imports não usados
  - Normaliza espaços em branco
  - Suporte a JS/TS, Python, Java, Ruby

### Modificado
- **Pipeline** (`src/core/pipeline.py`)
  - Coleta de métricas em tempo real durante execução
  - Campo `effectiveness` em `pipeline_result`
  - Campo `effectiveness` em cada item de `attempts_log`
  - Integração automática do sistema de permissões

- **Main CLI** (`src/main.py`)
  - Suporte a `--model-size` e múltiplos modelos
  - Timeouts separados (`--llm-timeout`, `--docker-timeout`)
  - Exibe modelo(s) usado(s) no log

- **Eval Runner** (`src/eval_runner.py`)
  - Suporte a timeouts granulares
  - Integração do ReproductionGrader

- **Agentes LLM** (`src/agents/planning_agent.py`, `src/agents/unified_steps_agent.py`, `src/agents/correction_agent.py`)
  - Suporte a timeout opcional em chamadas LLM
  - Tratamento específico de TimeoutError

### Compatibilidade
- ✅ Todas as mudanças são **retrocompatíveis**
- ✅ Valores padrão reproduzem comportamento anterior
- ✅ Sistema de eval existente continua funcionando
- ✅ Graders anteriores não foram alterados

### Documentação
- Adicionado `IMPLEMENTATION_SUMMARY.md` com detalhes completos
- Docstrings completas em todos os novos módulos
- Exemplos de uso em cada função principal

---

## Como Usar as Novas Funcionalidades

### Multi-modelo
```bash
# Modelo específico
python src/main.py data/sample.jsonl --model openai/gpt-5-mini

# Catálogo ativo small/all
python src/main.py data/sample.jsonl --model-size small

# Família registrada legada/benchmarkável
python src/main.py data/sample.jsonl --model-family qwen2.5-coder --family-tier all

# Catálogo ativo completo
python src/main.py data/sample.jsonl --model-size all
```

### Timeouts customizados
```bash
python src/main.py data/sample.jsonl \
  --llm-timeout 180 \
  --docker-timeout 900
```

### ReproductionGrader no eval
```bash
# Automaticamente incluído no eval_runner.py
python src/eval_runner.py data/sample.jsonl --output results.json
```

### Limpeza de código
```python
from src.utils.step_cleaner import clean_step_definition

cleaned = clean_step_definition(original_code, language='nodejs')
```

## [2026-04-06] - Gemini Provider Implementation

### Added
- **Gemini Provider completo** (`src/core/gemini_wrapper.py`):
  - Wrapper `ChatGemini` compatível com LangChain BaseChatModel
  - Usa `google-genai>=1.70.0` (mesmo SDK do approach baseline)
  - Suporta modelos: gemini-2.5-flash, gemini-2.5-pro, gemini-2.0-flash, etc.
  - Integração automática com GEMINI_API_KEY do .env
  - Interface consistente com ChatOllama (invoke, test_connection, etc.)

### Changed
- **`requirements.txt`**: Adicionado `google-genai>=1.70.0`
- **`src/core/model_config.py`**: Implementado provider Gemini em `create_llm()`
  - Agora cria instâncias de ChatGemini automaticamente
  - Suporte completo para configuração multi-modelo

### Usage
```bash
# Executar com Gemini
python src/main.py data/sample.jsonl --model gemini-2.5-flash

# Ou usar --model-size (inclui Gemini em small models)
python src/main.py data/sample.jsonl --model-size all
```

### Technical Details
- ChatGemini herda de `BaseChatModel` (LangChain)
- Lazy initialization do cliente Gemini
- Conversão automática de mensagens LangChain para prompts texto
- Logging de tokens (aproximado via contagem de palavras)
- Teste de conexão antes da execução

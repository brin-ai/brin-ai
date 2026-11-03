# BrinAI - Multi-Agent BDD Step Generator

Sistema multi-agente para geração automática de **step definitions BDD** (Behavior-Driven Development) usando LLMs, LangGraph, tools de grounding do repositório e validação real em Docker.

**Estado atual:** veja [docs/PROJECT_STATUS.md](./docs/PROJECT_STATUS.md) para o snapshot operacional de 2026-08-07.

## ✨ Features Principais

- 🤖 **Sistema multi-agente em LangGraph**: Planning → geração/correção → execução → finalização
- 🛠️ **LangChain tools/ReAct com fallback por capacidade do modelo**: tools nativas quando suportadas; parsing textual e fallback direto quando necessário
- 🔍 **RAG híbrido opcional**: semantic search 60% + BM25 30% + metadata 10%, feature-aware retrieval e filtro de domínio UI/API/DB/CLI
- 🌍 **Multi-linguagem**: Ruby, Java, JavaScript e TypeScript
- 🐳 **Validação Docker**: execução isolada, retry para falhas de infraestrutura e cleanup por snapshot
- 📊 **Métricas auditáveis**: JSON completo, summary JSON, CSV baseline-compatible, tool traces, custos LLM e trajetórias
- 🎯 **Agente unificado**: `UnifiedStepsAgent` gera step definitions para todas as linguagens suportadas
- 🥒 **Sucesso funcional por Cucumber**: summaries verdes de scenarios/steps são tratados como fonte autoritativa

## 📚 Documentação Completa

**📖 [Veja a documentação centralizada em `/docs/README.md`](./docs/README.md)**

**Regra de release:** toda mudança relevante enviada como release deve atualizar:
- [docs/CHANGES.md](/home/luciano/Documentos/Github/brin-ai/brin-ai/docs/CHANGES.md)
- [docs/README.md](/home/luciano/Documentos/Github/brin-ai/brin-ai/docs/README.md)
- [README.md](/home/luciano/Documentos/Github/brin-ai/brin-ai/README.md), quando houver impacto em uso, arquitetura, métricas ou capacidades

A documentação está organizada em:
- **Arquitetura** - Design do sistema e componentes
- **RAG** - Sistema de Retrieval-Augmented Generation com chunking BDD-specific
- **Agentes** - PlanningAgent, UnifiedStepsAgent, CorrectionAgent
- **Avaliação** - Métricas, benchmarks e comparações
- **Referências Científicas** - 22 papers que fundamentam a solução

### Documentos Principais:

| Documento | Descrição |
|-----------|-----------|
| [docs/README.md](./docs/README.md) | **Índice central** com todas as referências |
| [docs/PROJECT_STATUS.md](./docs/PROJECT_STATUS.md) | **Estado atual** do projeto, CLI, artefatos e métricas locais |
| [docs/CHANGES.md](./docs/CHANGES.md) | **Changelog oficial** de releases e mudanças relevantes |
| [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) | Arquitetura completa do sistema |
| [docs/AI_ENGINEERING_AGENT_ARCHITECTURE.md](./docs/AI_ENGINEERING_AGENT_ARCHITECTURE.md) | Diagrama arquitetural inspirado em *AI Engineering* |
| [docs/RAG.md](./docs/RAG.md) | **Sistema RAG** - Hybrid Search + Feature-Aware Retrieval |
| [docs/EVAL.md](./docs/EVAL.md) | Metodologia de avaliação |

---

## 🏗️ Arquitetura do Sistema

```
┌─────────────────────────────────────────────────────────────┐
│                      BrinAI Pipeline                        │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐     │ 
│  │   Planning   │──▶│   Unified    │──▶│  Correction  │     │
│  │    Agent     │   │ Steps Agent  │   │    Agent     │     │
│  └──────┬───────┘   └──────┬───────┘   └──────┬───────┘     │
│         │                  │                  │             │
│         │         ┌────────▼────────┐         │             │
│         │         │   RAG Manager   │         │             │
│         │         │ (Hybrid Search) │         │             │
│         │         └─────────────────┘         │             │
│         │                                     │             │
│         └─────────────────┬───────────────────┘             │
│                           │                                 │
│                    ┌──────▼──────┐   ┌─────────────┐        │
│                    │ Local Gate  │──▶│   Docker    │        │
│                    │ + Reranker  │   │ Validation  │        │
│                    └─────────────┘   └─────────────┘        │
└─────────────────────────────────────────────────────────────┘
```

**Fluxo**:
1. **PlanningAgent**: Analisa feature file e gera ExecutionPlan
2. **UnifiedStepsAgent**: Gera step definitions (com RAG opcional)
3. **Gate local**: valida sintaxe, linguagem, cobertura de steps e sinais de risco antes do Docker
4. **Docker execution**: executa testes em container isolado
5. **CorrectionAgent**: corrige erros usando JSON diff, search/replace ou regeneração completa
6. **Best attempt + trajectory tracking**: preserva a melhor tentativa observável, salva trajetórias e tool traces

---

## Linguagens Suportadas

| Linguagem   | Variantes Detectadas Automaticamente            | Arquivo de Build |
|-------------|------------------------------------------------|-----------------|
| `nodejs`    | TypeScript ou JavaScript; ts-node, babel-node, node | `package.json` / `tsconfig.json` |
| `java`      | JUnit 4, JUnit 5 ou TestNG; Maven ou Gradle    | `pom.xml` / `build.gradle` |
| `ruby`      | RSpec, Minitest ou padrão                      | `Gemfile`       |

---

## Instalação

**Pré-requisitos:** Python 3.10+, Docker, conta/chave do OpenRouter. Redis Stack é necessário para execuções com RAG.

```bash
# 1. Clonar e instalar dependências
git clone <repo>
cd brin-ai
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Configurar a chave do OpenRouter
export OPENROUTER_API_KEY="sua-chave-aqui"

# 3. Opcional: subir Redis para RAG
docker-compose up -d
```

---

## Uso

```bash
# Execução básica
python -B src/main.py data/sample.jsonl

# Com opções
python -B src/main.py data/sample.jsonl \
    --model openai/gpt-5-mini \
    --max-attempts 4 \
    --output results.json \
    --filter-lang nodejs

# Catálogo ativo completo (hoje: openai/gpt-5-mini)
python -B src/main.py data/sample.jsonl \
    --model-size all

# Família registrada específica
python -B src/main.py data/sample.jsonl \
    --model-family qwen2.5-coder

# Benchmark entre todas as famílias coder válidas
python -B src/main.py data/sample.jsonl \
    --benchmark-valid-coder-families

# Best-of-N na geração
python -B src/main.py data/sample.jsonl \
    --generation-samples 3

# Matriz RAG off/on, populando Redis antes da execução
python -B src/main.py data/sample.jsonl \
    --use-rag \
    --rag-populate

# Modo dry-run (gera código sem rodar Docker)
python -B src/main.py data/sample.jsonl --dry-run
```

**Todas as opções:**

| Argumento          | Padrão                  | Descrição                            |
|--------------------|-------------------------|--------------------------------------|
| `dataset`          | _(obrigatório)_         | Arquivo `.jsonl` ou `.json`          |
| `--model`          | `openai/gpt-5-mini`    | Modelo específico ou inferido por nome |
| `--openrouter-url` | `https://openrouter.ai/api/v1` | Base URL da API OpenRouter   |
| `--model-size`     | _(nenhum)_              | `small` \| `medium` \| `large` \| `all`; catálogo ativo atual só tem `small` |
| `--model-family`   | _(nenhum)_              | Família registrada, ex: `qwen2.5-coder` |
| `--benchmark-valid-coder-families` | `False` | Executa todas as famílias coder válidas |
| `--family-tier`    | `all`                   | Faixa usada com `--model-family` ou benchmark de famílias |
| `--max-attempts`   | `4`                     | Tentativas máximas por snapshot      |
| `--generation-samples` | `1`                 | Best-of-N na geração, escolhido pelo gate |
| `--llm-timeout`    | `300`                   | Timeout LLM em segundos              |
| `--docker-timeout` / `--timeout` | `600`      | Timeout Docker em segundos           |
| `--output`         | `agent_results.json`    | Arquivo de resultado JSON            |
| `--log`            | `logs/agent_<ts>.txt`   | Arquivo de log                       |
| `--filter-repo`    | _(nenhum)_              | Filtra por substring do repositório  |
| `--filter-lang`    | _(nenhum)_              | `nodejs` \| `java` \| `ruby`         |
| `--dry-run`        | `False`                 | Pula execução Docker                 |
| `--no-prune`       | `False`                 | Não limpa Docker após cada snapshot  |
| `--prune-per-snapshot` | `False`             | Compatibilidade: cleanup por snapshot já é o padrão |
| `--correction-mode` | `baseline_json_diff`   | `baseline_json_diff` \| `search_replace_first` |
| `--benchmark-correction` | `False`           | Roda benchmark A/B entre estratégias de correção |
| `--use-rag`        | `False`                 | Executa matriz `rag_off` + `rag_on` para cada snapshot/modelo |
| `--rag-populate`   | `False`                 | Popula o vector store Redis antes da execução com RAG |

---

## Formato do Dataset

Arquivo `.jsonl` (um JSON por linha):

```json
{
  "repository": "org_repo-name",
  "language": "nodejs",
  "snapshot_path": "/abs/path/to/snapshot",
  "feature_content": "Feature: Login\n  Scenario: ...\n    Given ...",
  "scenario_name": "Register with valid credentials",
  "step_definitions_files": [
    {
      "name": "controller.steps.ts",
      "path": "tests/.../controller.steps.ts",
      "abs_path": "/abs/path/to/file",
      "content": ""
    }
  ],
  "system_code_files": [
    { "name": "User.ts", "path": "src/User.ts", "content": "..." }
  ],
  "commands": ["docker-compose -f docker-compose.test.yml up --abort-on-container-exit"]
}
```

---

## 📖 Estrutura do Projeto

```
brin-ai/
├── src/
│   ├── main.py                       # Entrypoint CLI
│   ├── agents/
│   │   ├── planning_agent.py         # PlanningAgent
│   │   ├── unified_steps_agent.py    # UnifiedStepsAgent (todas linguagens)
│   │   └── correction_agent.py       # CorrectionAgent com diffs
│   ├── core/
│   │   ├── pipeline.py               # Orquestrador principal
│   │   ├── trajectory_saver.py       # Tracking de trajetórias
│   │   ├── error_analysis.py         # Histórico/análise de erros
│   │   ├── language_router.py        # Detecção por target + build file próximo
│   │   └── patch_reranker.py         # Ranking local de candidatos de patch
│   ├── rag/
│   │   ├── bdd_chunker.py           # Chunking BDD-specific
│   │   ├── hybrid_retriever.py      # Busca híbrida
│   │   ├── vector_store.py          # Redis vector store
│   │   └── rag_manager.py           # Manager centralizado
│   └── utils/
│       ├── cucumber_parser.py       # Parsing de output Cucumber
│       └── code_extractor.py        # Extração/sanitização de código
├── docs/
│   ├── README.md                    # Índice da documentação
│   ├── PROJECT_STATUS.md            # Estado atual do projeto
│   ├── ARCHITECTURE.md              # Arquitetura do sistema
│   ├── RAG.md                       # Sistema RAG
│   └── EVAL.md                      # Avaliação
├── data/
│   └── RAGDataset.jsonl            # Dataset para RAG (2181 entries)
├── scripts/
│   └── populate_rag.py             # Script para popular RAG
└── output/
    ├── agents_results.json         # Resultados completos
    ├── agents_results_summary.json # Resumo agregado
    ├── agents_results_metrics.csv  # CSV baseline-compatible
    ├── agents_results_tool_traces.json
    └── trajectories/               # Trajetórias salvas por modelo
```

---

## Saída

O arquivo `agent_results.json` contém um array com o resultado de cada execução:

```json
[
  {
    "repository": "org_repo",
    "language": "nodejs",
    "success": true,
    "attempts": 2,
    "final_code": "import { Given, When, Then } from '@cucumber/cucumber';\n...",
    "cucumber_metrics": {
      "scenarios": { "passed": 1, "failed": 0, "total": 1 },
      "steps": { "passed": 5, "failed": 0, "total": 5 }
    },
    "elapsed_s": 206,
    "attempts_log": [...]
  }
]
```

Além do JSON principal, a CLI gera:

- `*_summary.json`: contagem de execuções, sucessos/falhas e custo LLM agregado
- `*_metrics.csv`: CSV no formato baseline + campos agenticos (`rag_mode`, tool calls, custos por agente, winning agent)
- `*_tool_traces.json`: sequência de tools por estágio/tentativa
- `output/trajectories/`: código, metadados e replay por tentativa

---

## 📚 Referências Científicas

Este projeto é baseado em pesquisas de ponta em:

### RAG & Information Retrieval:
- **Lewis et al. (2020)** - RAG original
- **Robertson & Zaragoza (2009)** - BM25
- **Malkov & Yashunin (2018)** - HNSW
- **Reimers & Gurevych (2019)** - Sentence-BERT

### Code Generation & Understanding:
- **Feng et al. (2020)** - CodeBERT
- **Husain et al. (2019)** - CodeSearchNet
- **Chen et al. (2021)** - Evaluating LLMs on Code
- **Drain et al. (2021)** - Bug-Fix Generation

### Agentic Systems:
- **Wang et al. (2023)** - Survey on LLM Agents
- **Yang et al. (2023)** - SWE-agent
- **Hong et al. (2023)** - MetaGPT

📖 **[Lista completa de 22 referências](./docs/README.md#referências-científicas)**

---

## 🤝 Contribuindo

Contribuições são bem-vindas! Por favor:
1. Consulte [docs/README.md](./docs/README.md) para entender a arquitetura
2. Mantenha referências científicas quando adicionar features
3. Atualize a documentação relevante
4. Adicione testes quando possível

---

## 📄 Licença

MIT License - veja LICENSE para detalhes.

---

## 📞 Contato

Para dúvidas, sugestões ou colaborações, abra uma issue no GitHub.

---

**Última atualização**: 2026-08-07  
**Versão**: estado operacional LangGraph + OpenRouter + RAG híbrido opcional

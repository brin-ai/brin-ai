# BrinAI - Multi-Agent BDD Step Generator

Sistema multi-agente inovador para geração automática de **step definitions BDD** (Behavior-Driven Development) usando LLMs. Comparável a sistemas como SWE-Agent, OpenDevin e GitHub Copilot, mas especializado em testes BDD.

## ✨ Features Principais

- 🤖 **Sistema Multi-Agente**: Pipeline completo (Planning → Steps → Correction)
- 🛠️ **LangChain Tools (@tool) com fallback por modelo**: usa tools nativas quando o modelo suporta; fallback determinístico quando não suporta
- 🔍 **RAG Híbrido Avançado** (v4.0): 
  - ✅ Hybrid Search (Semantic 60% + BM25 30% + Metadata 10%)
  - ✅ Feature-Aware Retrieval (hierarchical: features → steps)
  - ✅ Domain Filtering (UI/API/DB/CLI auto-detection)
  - ✅ 7,240 chunks enriquecidos com feature context
- 🌍 **Multi-Linguagem**: Suporte a Ruby, TypeScript, JavaScript, Java
- 🐳 **Validação Docker**: Execução isolada e segura
- 📊 **Trajectory Tracking**: Rastreamento completo para análise e pesquisa
- 🎯 **Agente Unificado**: Um agente robusto para todas as linguagens
- 📚 **Respaldo Científico**: Baseado em 22+ papers de RAG, Code Generation e Agentic Systems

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
| [docs/CHANGES.md](./docs/CHANGES.md) | **Changelog oficial** de releases e mudanças relevantes |
| [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) | Arquitetura completa do sistema |
| [docs/AI_ENGINEERING_AGENT_ARCHITECTURE.md](./docs/AI_ENGINEERING_AGENT_ARCHITECTURE.md) | Diagrama arquitetural inspirado em *AI Engineering* |
| [docs/RAG.md](./docs/RAG.md) | 🆕 **Sistema RAG v4.0** - Hybrid Search + Feature-Aware Retrieval (Phases 1-3) |
| [docs/EVAL.md](./docs/EVAL.md) | Metodologia de avaliação |

---

## 🏗️ Arquitetura do Sistema

```
┌─────────────────────────────────────────────────────────────┐
│                      BrinAI Pipeline                        │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   │
│  │   Planning   │──▶│    Steps     │──▶│  Correction  │   │
│  │    Agent     │   │    Agent     │   │    Agent     │   │
│  └──────┬───────┘   └──────┬───────┘   └──────┬───────┘   │
│         │                  │                   │            │
│         │         ┌────────▼────────┐         │            │
│         │         │   RAG Manager   │         │            │
│         │         │ (Hybrid Search) │         │            │
│         │         └─────────────────┘         │            │
│         │                                     │            │
│         └─────────────────┬──────────────────┘            │
│                           │                                │
│                    ┌──────▼──────┐                        │
│                    │   Docker    │                        │
│                    │  Validation │                        │
│                    └─────────────┘                        │
└─────────────────────────────────────────────────────────────┘
```

**Fluxo**:
1. **PlanningAgent**: Analisa feature file e gera ExecutionPlan
2. **UnifiedStepsAgent**: Gera step definitions (com RAG opcional)
3. **Validação sintática**: Pre-validação antes do Docker
4. **Docker execution**: Executa testes em container isolado
5. **CorrectionAgent**: Corrige erros usando diffs cirúrgicos (com RAG opcional)
6. **TrajectorySaver**: Salva toda a trajetória para análise

---

## Linguagens Suportadas

| Linguagem   | Variantes Detectadas Automaticamente            | Arquivo de Build |
|-------------|------------------------------------------------|-----------------|
| `nodejs`    | TypeScript ou JavaScript; ts-node, babel-node  | `package.json`  |
| `java`      | JUnit 4, JUnit 5 ou TestNG; Maven ou Gradle    | `pom.xml` / `build.gradle` |
| `ruby`      | RSpec, Minitest ou padrão                      | `Gemfile`       |

---

## Instalação

**Pré-requisitos:** Python 3.10+, Docker, conta/chave do OpenRouter

```bash
# 1. Clonar e instalar dependências
git clone <repo>
cd poc-brin-ai
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Configurar a chave do OpenRouter
export OPENROUTER_API_KEY="sua-chave-aqui"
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

# Catálogo ativo completo (OpenRouter)
python -B src/main.py data/sample.jsonl \
    --model-size all

# Família registrada específica
python -B src/main.py data/sample.jsonl \
    --model-family qwen2.5-coder

# Benchmark entre todas as famílias coder válidas
python -B src/main.py data/sample.jsonl \
    --benchmark-valid-coder-families

# Modo dry-run (gera código sem rodar Docker)
python -B src/main.py data/sample.jsonl --dry-run
```

**Todas as opções:**

| Argumento          | Padrão                  | Descrição                            |
|--------------------|-------------------------|--------------------------------------|
| `dataset`          | _(obrigatório)_         | Arquivo `.jsonl` ou `.json`          |
| `--model`          | `minimax/minimax-m2.5`  | Modelo específico                    |
| `--openrouter-url` | `https://openrouter.ai/api/v1` | Base URL da API OpenRouter   |
| `--model-family`   | _(nenhum)_              | Família registrada, ex: `qwen2.5-coder` |
| `--benchmark-valid-coder-families` | `False` | Executa todas as famílias coder válidas |
| `--family-tier`    | `all`                   | Faixa usada com `--model-family` ou benchmark de famílias |
| `--max-attempts`   | `4`                     | Tentativas máximas por snapshot      |
| `--timeout`        | `600`                   | Timeout Docker em segundos           |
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
│   │   └── error_history.py          # Histórico de erros
│   ├── rag/
│   │   ├── bdd_chunker.py           # Chunking BDD-specific
│   │   ├── hybrid_retriever.py      # Busca híbrida
│   │   ├── vector_store.py          # Redis vector store
│   │   └── rag_manager.py           # Manager centralizado
│   └── utils/
│       ├── validation.py            # Validação de sintaxe
│       └── code_extraction.py       # Extração de código
├── docs/
│   ├── README.md                    # Índice da documentação
│   ├── ARCHITECTURE.md              # Arquitetura do sistema
│   ├── RAG.md                       # Sistema RAG
│   └── EVAL.md                      # Avaliação
├── data/
│   └── RAGDataset.jsonl            # Dataset para RAG (2181 entries)
├── scripts/
│   └── populate_rag.py             # Script para popular RAG
└── output/
    └── trajectories/               # Trajetórias salvas por modelo
```

---

## Saída

O arquivo `agent_results.json` contém um array com o resultado de cada snapshot:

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

**Última atualização**: 2026-04-07  
**Versão**: 2.0 (RAG BDD-Specific + Unified Agent)

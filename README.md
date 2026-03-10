# BrinAI — Geração Automática de Step Definitions com Multi-Agentes LLM

Sistema de **três agentes LLM especializados** para geração, execução e correção automática de step definitions Cucumber BDD em múltiplas linguagens. Utiliza **Ollama** (LLM local) + **LangChain** + **Docker** para um pipeline completamente autônomo.

---

## Visão Geral

```
dataset.jsonl ──► PlanningAgent ──► StepsAgent ──► Docker ──► CorrectionAgent ──► Resultado
                      │                │               │             │
                   Analisa          Gera código    Executa        Corrige
                   contexto         com prefilling   testes        erros
```

O sistema lê snapshots de repositórios (cenários BDD que falham), gera implementações de steps, executa os testes via Docker e itera com correções até os testes passarem — ou até atingir o limite de tentativas.

---

## Linguagens Suportadas

| Linguagem   | Variantes Detectadas Automaticamente            | Arquivo de Build |
|-------------|------------------------------------------------|-----------------|
| `nodejs`    | TypeScript ou JavaScript; ts-node, babel-node  | `package.json`  |
| `java`      | JUnit 4, JUnit 5 ou TestNG; Maven ou Gradle    | `pom.xml` / `build.gradle` |
| `ruby`      | RSpec, Minitest ou padrão                      | `Gemfile`       |

---

## Instalação

**Pré-requisitos:** Python 3.10+, Docker, Ollama

```bash
# 1. Clonar e instalar dependências
git clone <repo>
cd poc-brin-ai
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Baixar o modelo LLM (ou qualquer modelo Ollama)
ollama pull qwen2.5-coder:14b
```

---

## Uso

```bash
# Execução básica
python -B src/main.py data/sample.jsonl

# Com opções
python -B src/main.py data/sample.jsonl \
    --model qwen2.5-coder:14b \
    --max-attempts 4 \
    --output results.json \
    --filter-lang nodejs

# Modo dry-run (gera código sem rodar Docker)
python -B src/main.py data/sample.jsonl --dry-run
```

**Todas as opções:**

| Argumento          | Padrão                  | Descrição                            |
|--------------------|-------------------------|--------------------------------------|
| `dataset`          | _(obrigatório)_         | Arquivo `.jsonl` ou `.json`          |
| `--model`          | `qwen2.5-coder:14b`     | Modelo Ollama                        |
| `--ollama-url`     | `http://localhost:11434`| URL do servidor Ollama               |
| `--max-attempts`   | `4`                     | Tentativas máximas por snapshot      |
| `--timeout`        | `600`                   | Timeout Docker em segundos           |
| `--output`         | `agent_results.json`    | Arquivo de resultado JSON            |
| `--log`            | `logs/agent_<ts>.txt`   | Arquivo de log                       |
| `--filter-repo`    | _(nenhum)_              | Filtra por substring do repositório  |
| `--filter-lang`    | _(nenhum)_              | `nodejs` \| `java` \| `ruby`         |
| `--dry-run`        | `False`                 | Pula execução Docker                 |
| `--no-prune`       | `False`                 | Não limpa Docker após cada snapshot  |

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

## Estrutura do Projeto

```
poc-brin-ai/
├── src/
│   ├── main.py                     # Entrypoint CLI
│   ├── agents/
│   │   ├── base_agent.py           # BaseAgent (LangChain)
│   │   ├── planning_agent.py       # Agente de planejamento
│   │   ├── steps_agent.py          # Agente gerador de steps
│   │   └── correction_agent.py     # Agente de correção
│   ├── core/
│   │   ├── pipeline.py             # Orquestrador do pipeline
│   │   ├── project_info.py         # Detecção dinâmica de projeto
│   │   ├── error_analysis.py       # Análise e histórico de erros
│   │   └── docker_runner.py        # Execução Docker
│   └── utils/
│       ├── logger.py               # Logging compartilhado
│       ├── cucumber_parser.py      # Parser de output Cucumber
│       └── code_extractor.py       # Extração de código de respostas LLM
├── data/
│   └── sample.jsonl                # Dataset de snapshots
├── logs/                           # Logs gerados automaticamente
├── agent_results.json              # Resultados gerados
└── requirements.txt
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

## Documentação Técnica

Para descrições detalhadas de cada componente, incluindo definições formais, fluxo de dados entre agentes e decisões arquiteturais, consulte:

**[ARCHITECTURE.md](ARCHITECTURE.md)** — Documentação completa da arquitetura (adequada para papers acadêmicos)

---

## Referências

- [LangChain](https://python.langchain.com/)
- [Ollama](https://ollama.ai/)
- [Cucumber BDD](https://cucumber.io/)
- [ChatOllama — LangChain](https://python.langchain.com/docs/integrations/chat/ollama/)

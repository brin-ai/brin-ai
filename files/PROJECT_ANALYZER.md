# Sistema de Análise de Projeto — ProjectAnalyzer

## 📋 Visão Geral

O `ProjectAnalyzer` é um sistema que analisa repositórios BDD para extrair conhecimento útil que ajuda na geração e correção de step definitions. Inspirado em ferramentas como SWE-Agent, OpenHands/AutoDevin e Copilot.

## 🎯 Objetivos

1. **Entender o projeto** antes de gerar código
2. **Identificar utilities e helpers** disponíveis
3. **Detectar padrões** de código (HTTP clients, assertion libs, setup patterns)
4. **Fornecer contexto** rico para StepsAgent e CorrectionAgent

## ⚠️ Restrição Crítica

**NUNCA olha para step definitions originais** (ground truth). Apenas analisa:
- ✅ Arquivos de suporte (`support/`, `helpers/`, `utils/`)
- ✅ Package managers (`package.json`, `Gemfile`, `requirements.txt`)
- ✅ Hooks e setup files
- ❌ Step definitions (`.steps.ts`, `step_definitions.js`, etc)
- ❌ Feature files (`.feature`)

## 🏗️ Arquitetura

```
ProjectAnalyzer
    ↓
analyze(repository, snapshot_path, language)
    ↓
ProjectKnowledge {
    - common_imports: ["import axios from 'axios'", ...]
    - available_utilities: {"helper::makeRequest": "makeRequest(url)"}
    - http_client: "axios"
    - assertion_library: "chai"
    - setup_patterns: ["BeforeAll usage detected"]
    - code_patterns: ["Use async/await", ...]
}
    ↓
to_context_string() → Injected in prompts
```

## 📚 Classes Principais

### `ProjectKnowledge`

Armazena conhecimento extraído do projeto.

**Atributos principais:**
- `common_imports`: Lista de imports encontrados em helpers
- `available_utilities`: Dicionário de funções helper disponíveis
- `http_client`: Cliente HTTP detectado (axios, supertest, fetch)
- `assertion_library`: Biblioteca de assertions (chai, jest)
- `setup_patterns`: Padrões de setup/teardown (BeforeAll, AfterAll)
- `code_patterns`: Padrões de código recomendados

**Método chave:**
```python
knowledge.to_context_string(max_chars=2000) -> str
```
Formata o conhecimento para inclusão em prompts (markdown).

### `ProjectAnalyzer`

Executa a análise do projeto.

**Uso:**
```python
from src.core.project_analyzer import analyze_project

knowledge = analyze_project(
    snapshot_path="/path/to/repo",
    repository="owner/repo-name",
    language="nodejs"
)

# Inject in prompt
context = knowledge.to_context_string()
```

## 🔍 Estratégias de Análise

### 1. Identificação de Arquivos de Suporte

**INCLUDE patterns:**
- `support/`, `helpers/`, `utils/`, `lib/`, `common/`, `shared/`
- `hooks.ts`, `hooks.js`, `setup.ts`, `setup.js`
- `world.ts`, `world.js`
- `package.json`, `Gemfile`, `requirements.txt`

**IGNORE patterns (ground truth):**
- `steps.ts`, `steps.js`
- `step_definitions.ts`, `step_definitions.js`
- `step_defs.ts`, `step_defs.js`
- `.feature` files

### 2. Extração de Imports

Detecta imports/requires em arquivos de suporte:

```javascript
// Detecta:
import axios from 'axios';
import { expect } from 'chai';
const supertest = require('supertest');

// Ignora imports relativos internos:
import './internal-helper';  // ❌
```

### 3. Detecção de Utilities

Encontra funções exportadas:

```javascript
// Detecta:
export async function makeRequest(url: string) { ... }
export const validateData = (data) => { ... }

// Armazena como:
// "helpers.ts::makeRequest": "makeRequest(url: string)"
// "helpers.ts::validateData": "validateData(data)"
```

### 4. Identificação de Bibliotecas

**HTTP Clients:**
- axios → `knowledge.http_client = "axios"`
- supertest → `knowledge.http_client = "supertest"`
- node-fetch → `knowledge.http_client = "fetch"`

**Assertion Libraries:**
- chai → `knowledge.assertion_library = "chai"`
- jest → `knowledge.assertion_library = "jest"`

**Database Helpers:**
- mongoose, sequelize, typeorm, prisma → `knowledge.db_helpers`

### 5. Extração de Padrões

Detecta:
- Setup/teardown hooks: `BeforeAll`, `AfterAll`, `Before`, `After`
- Uso de async/await
- TypeScript vs JavaScript
- Padrões de testes HTTP

## 🔗 Integração com Agentes

### PlanningAgent

```python
# Em planning_agent.py (já integrado)
project_knowledge = analyze_project(snapshot_path, repository, language)

plan = ExecutionPlan(
    # ...
    project_knowledge=project_knowledge,  # NOVO
)

# Injeta no contexto
context = plan.to_prompt_context()  # Inclui project_knowledge automaticamente
```

### StepsAgent & CorrectionAgent

O conhecimento é injetado automaticamente via `ExecutionPlan.to_prompt_context()`:

```
## 📚 Conhecimento do Projeto: owner/repo

### Imports Comuns (use estes):
  - import axios from 'axios';
  - import { expect } from 'chai';

### 🌐 HTTP Client: Use `axios` para requests HTTP

### ✅ Assertions: Use `chai` para validações

### 🛠️ Utilities Disponíveis:
  - makeRequest(url: string)
  - validateResponse(data)

### ⚙️ Setup/Teardown Patterns:
  - BeforeAll usage detected
```

## 📊 Exemplo Real

### Repositório de entrada:
```
my-bdd-tests/
├── package.json           ← Analisa (dependencies)
├── support/
│   ├── helpers.ts         ← Analisa (utilities)
│   └── hooks.ts           ← Analisa (setup patterns)
├── features/
│   ├── api.feature        ← IGNORA
│   └── steps/
│       └── api.steps.ts   ← IGNORA (ground truth!)
```

### ProjectKnowledge gerado:
```python
ProjectKnowledge(
    repository="my-bdd-tests",
    language="nodejs",
    support_files=["support/helpers.ts", "support/hooks.ts", "package.json"],
    common_imports=[
        "import axios from 'axios';",
        "import { expect } from 'chai';"
    ],
    available_utilities={
        "helpers.ts::makeRequest": "makeRequest(url: string)",
        "helpers.ts::validateData": "validateData(data)"
    },
    http_client="axios",
    assertion_library="chai",
    setup_patterns=["BeforeAll usage detected"],
    code_patterns=[
        "Usa async/await para operações assíncronas",
        "Projeto TypeScript - use tipagem",
        "Use axios para chamadas HTTP nos steps",
        "Use chai para assertions/validações"
    ]
)
```

### Contexto injetado no prompt:
```markdown
## 📚 Conhecimento do Projeto: my-bdd-tests

### Imports Comuns (use estes):
  - import axios from 'axios';
  - import { expect } from 'chai';

### 🌐 HTTP Client: Use `axios` para requests HTTP
### ✅ Assertions: Use `chai` para validações

### 🛠️ Utilities Disponíveis:
  - makeRequest(url: string)
  - validateData(data)

### ⚙️ Setup/Teardown Patterns:
  - BeforeAll usage detected
```

## ✅ Testes

14 testes cobrindo:
- ✅ Identificação correta de support files
- ✅ Exclusão de step definitions (ground truth)
- ✅ Extração de imports, utilities, patterns
- ✅ Detecção de HTTP clients e assertion libs
- ✅ Formatação de contexto
- ✅ Limite de caracteres (max_chars)
- ✅ Testes de integração

Executar:
```bash
pytest src/core/test_project_analyzer.py -v
```

## 🎯 Benefícios

### Para StepsAgent:
- Sabe quais libraries usar (axios vs fetch vs supertest)
- Conhece helpers disponíveis (reutiliza ao invés de reinventar)
- Aplica patterns corretos (async/await, TypeScript)

### Para CorrectionAgent:
- Sugere utilities existentes quando código está incorreto
- Ajusta imports para usar bibliotecas corretas
- Identifica quando código usa pattern errado

### Para Performance:
- **Reduz tentativas:** Código mais correto na primeira geração
- **Reduz tokens:** Reutiliza helpers ao invés de gerar tudo do zero
- **Melhora qualidade:** Código consistente com o resto do projeto

## 🔮 Evoluções Futuras

1. **Cache por repositório:** Reutilizar análise entre snapshots do mesmo repo
2. **Análise incremental:** Atualizar apenas arquivos modificados
3. **Semantic search:** Encontrar utilities similares por descrição
4. **Learning loop:** Aprender quais patterns funcionam melhor
5. **Análise de testes existentes:** Identificar patterns de sucesso (sem olhar ground truth!)

## 📝 Referências

**Inspirações:**
- [SWE-Agent](https://github.com/princeton-nlp/SWE-agent) - Agent que resolve GitHub issues
- [OpenHands/AutoDevin](https://github.com/OpenDevin/OpenDevin) - Autonomous coding agent
- GitHub Copilot - Code completion com contexto
- Claude Code - Project understanding

**Conceitos-chave aplicados:**
- **Static analysis:** Parse de código para extrair estrutura
- **Dynamic exploration:** Navegação inteligente por repositório
- **Semantic understanding:** Identificação de padrões e bibliotecas
- **Context injection:** Fornece conhecimento relevante sem overwhelm

## 📄 Arquivos

- `src/core/project_analyzer.py` (460 linhas) - Implementação principal
- `src/core/test_project_analyzer.py` (350 linhas) - Suite de testes
- `src/agents/planning_agent.py` (modificado) - Integração
- `files/PROJECT_ANALYZER.md` (este arquivo) - Documentação

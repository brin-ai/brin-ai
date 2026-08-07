# BrinAI — Arquitetura Técnica

> Documentação de referência para análise acadêmica e construção de diagramas.
>
> Para a visão agentic inspirada em *AI Engineering*, veja também:
> [AI_ENGINEERING_AGENT_ARCHITECTURE.md](./AI_ENGINEERING_AGENT_ARCHITECTURE.md)
>
> Estado operacional atual: [PROJECT_STATUS.md](./PROJECT_STATUS.md).

---

## 1. Visão Sistêmica

**BrinAI** é um sistema de geração automática de *step definitions* para frameworks BDD (Cucumber) utilizando um pipeline multi-agente com LangGraph. O sistema opera de forma autônoma: recebe como entrada cenários de teste escritos em Gherkin, produz o código de implementação correspondente e valida a implementação por meio de gate local e execução real dos testes em contêineres Docker.

### Premissas de Design

| Premissa | Decisão |
|----------|---------|
| Sem versões fixas de linguagem/biblioteca | Detecção dinâmica via leitura de arquivos de build |
| Provider operacional | OpenRouter por padrão (`openai/gpt-5-mini`); Ollama e Gemini permanecem suportados por seleção explícita |
| Orquestração | LangGraph com nós `plan`, `attempt`, `execute` e `finish` |
| Garantia de patterns corretos | Prefill quando o provider suporta; validação local de step coverage e fallback determinístico quando não suporta |
| Aprendizado entre tentativas | Histórico local/repo, fault analysis e best-attempt preservam sinais de tentativas anteriores |
| Resistência a loops e regressões | Detecção de ciclo, regeneração controlada e regression guard para não perder a melhor tentativa observável |

---

## 2. Componentes Principais

```
┌──────────────────────────────────────────────────────────────────┐
│                          ENTRYPOINT                              │
│   main.py  ──  CLI parsing  ──  LLM init  ──  Pipeline.run()     │
└─────────────────────────────┬────────────────────────────────────┘
                              │
              ┌───────────────▼───────────────┐
              │          PIPELINE             │
              │  (orquestrador de tentativas) │
              └───┬───────────┬───────────┬───┘
                  │           │           │
         ┌────────▼──┐  ┌─────▼─────┐  ┌─▼───────────┐
         │ Planning  │  │ Unified   │  │ Correction  │
         │  Agent    │  │ StepsAg.  │  │   Agent     │
         └────────┬──┘  └─────┬─────┘  └─▬───────────┘
                  │           │           │
         ┌────────▼───────────▼───────────▼─────────┐
         │           CAMADA DE SUPORTE              │
         │  ProjectInfo · Tools · Local Gate        │
         │  Docker · CucumberParser · ToolTrace     │
         └──────────────────────────────────────────┘
```

---

## 3. Fluxo de Dados — Diagrama de Sequência

```
main.py          Pipeline         PlanningAgent   UnifiedStepsAgent   Gate/Docker    CorrectionAgent
   │                │                   │               │          │              │
   │ run(snapshot)  │                   │               │          │              │
   │───────────────►│                   │               │          │              │
   │                │ plan(snapshot)    │               │          │              │
   │                │──────────────────►│               │          │              │
   │                │    ExecutionPlan  │               │          │              │
   │                │◄──────────────────│               │          │              │
   │                │                   │               │          │              │
   │         ┌──────┤ LOOP (até max_attempts)           │          │              │
   │         │      │                   │               │          │              │
   │         │ ATT1 │ generate(plan)    │               │          │              │
   │         │      │────────────────────────────────►  │          │              │
   │         │      │       code + tool trace           │          │              │
   │         │      │◄────────────────────────────────  │          │              │
   │         │      │                   │               │          │              │
   │         │      │ run_docker(cmds)  │               │          │              │
   │         │      │──────────────────────────────────────────►   │              │
   │         │      │   {returncode, full_log}          │          │              │
   │         │      │◄──────────────────────────────────────────   │              │
   │         │      │                   │               │          │              │
   │         │      │ cucumber_metrics_passed()?        │          │              │
   │         │      │── YES ──────────────────────────────────────────────────── ► break
   │         │      │── NO  ──► ErrorAnalysis + ErrorHistory.add()                │
   │         │      │                   │               │          │              │
   │         │ ATT2+│ correct(plan, code, log, history) │          │              │
   │         │      │────────────────────────────────────────────────────────────►
   │         │      │      corrected_code               │          │              │
   │         │      │◄───────────────────────────────────────────────────────────
   │         └──────┤ (volta ao Docker)                 │          │              │
   │                │                   │               │          │              │
   │    result dict │                   │               │          │              │
   │◄───────────────│                   │               │          │              │
```

---

## 4. Definição Formal de Cada Etapa

### 4.1 Etapa de Entrada — Dataset Loader

**Módulo:** `src/main.py → _load_dataset()`

**Definição:**  
Responsável por ler e normalizar o dataset de snapshots de repositórios. Suporta três formatos: JSONL (um JSON por linha), JSON array puro e JSON com chave `"repositories"`.

**Entradas:**
- Arquivo `.jsonl` ou `.json` no sistema de arquivos

**Saída:**
- `List[dict]` — lista de snapshots normalizados

**Campos obrigatórios por snapshot:**

| Campo | Tipo | Descrição |
|-------|------|-----------|
| `repository` | `str` | Identificador do repositório (ex.: `"org_repo"`) |
| `language` | `str` | `"nodejs"` \| `"java"` \| `"ruby"` |
| `snapshot_path` | `str` | Caminho absoluto do snapshot no sistema de arquivos |
| `feature_content` | `str` | Conteúdo completo do arquivo `.feature` (Gherkin) |
| `scenario_name` | `str` | Nome exato do cenário a ser implementado |
| `step_definitions_files` | `List[dict]` | Arquivos onde o código será escrito |
| `system_code_files` | `List[dict]` | Código-fonte do sistema (contexto para o LLM) |
| `commands` | `List[str]` | Comandos Docker para executar os testes |

---

### 4.2 Etapa de Detecção de Contexto — ProjectInfo

**Módulo:** `src/core/project_info.py`

**Definição:**  
Detecta dinamicamente o ambiente de projeto sem nenhum valor fixo pré-configurado. Lê os arquivos de configuração reais do repositório para determinar linguagem exata, versão do runtime, framework de teste e dependências disponíveis.

**Entradas:**
- `language: str` — linguagem declarada no snapshot
- `snapshot_path: str` — diretório raiz do snapshot

**Processo de Detecção:**

| Linguagem | Arquivo Lido | O que Detecta |
|-----------|-------------|---------------|
| Node.js   | `package.json` | TypeScript vs JS; ts-node vs babel-node vs node; todas as deps com versão |
| Java      | `pom.xml` / `build.gradle` | Maven vs Gradle; JUnit4 vs JUnit5 vs TestNG; versão cucumber-jvm |
| Ruby      | `Gemfile` | RSpec vs Minitest vs padrão; versões das gems |

**Saída — `ProjectInfo` (dataclass):**

```python
ProjectInfo:
    language: str                  # "nodejs" | "java" | "ruby"
    is_typescript: bool            # (Node.js) TypeScript detectado?
    node_runner: str | None        # (Node.js) "ts-node" | "babel-node" | "node"
    build_tool: str | None         # (Java) "maven" | "gradle"
    java_runner: str | None        # (Java) "junit4" | "junit5" | "testng"
    ruby_test_framework: str|None  # (Ruby) "rspec" | "minitest" | "default"
    declared_deps: Dict[str, str]  # todas as dependências detectadas {nome: versão}
    build_file_name: str           # nome do arquivo de build (ex.: "package.json")
    build_file_content: str        # conteúdo completo do arquivo de build
    file_extension: str            # ".ts" | ".js" | ".java" | ".rb"
```

**Métodos:**
- `format_lang_context() → str` — Descrição textual do ambiente para prompts LLM
- `format_deps_for_prompt() → str` — Lista formatada de dependências disponíveis

---

### 4.3 Agente 1 — PlanningAgent

**Módulo:** `src/agents/planning_agent.py`

**Definição:**  
Agente LLM responsável por analisar o contexto do snapshot e produzir um plano de execução estruturado (`ExecutionPlan`) que serve como contrato de dados entre todos os agentes subsequentes. É o único agente que tem contato com o snapshot bruto — os demais recebem apenas o `ExecutionPlan`.

**Entradas:**
- `snapshot: dict` — snapshot bruto carregado do dataset

**Processo:**

1. **Detecção determinística:** Instancia `ProjectInfo` para detectar o ambiente
2. **Extração de steps:** Lê o `feature_content` e extrai os steps do `scenario_name` alvo, preservando os keywords (Given/When/Then/And/But) e expandindo `And`/`But` para o keyword principal anterior
3. **Formatação de contexto:** Serializa `lang_context`, `deps_context` e `system_code_summary` para uso em prompts
4. **Chamada LLM:** Solicita ao modelo uma estratégia de alto nível e lista de pitfalls potenciais em formato JSON

**Chamada LLM:**
```
Input:  Cenário Gherkin + lista de steps + deps disponíveis + code files de referência
Output: { "strategy": "...", "warnings": ["...", "..."] }
```

**Saída — `ExecutionPlan` (dataclass):**

```python
ExecutionPlan:
    # Identificação
    repository: str              # nome do repositório
    language: str                # "nodejs" | "java" | "ruby"
    snapshot_path: str           # caminho absoluto do snapshot
    target_file: str             # arquivo onde o código será escrito
    file_extension: str          # extensão do arquivo gerado

    # Contexto detectado
    project_info: ProjectInfo    # ambiente completo detectado

    # Conteúdo BDD
    feature_content: str         # arquivo .feature completo
    scenario_name: str           # nome do cenário alvo
    steps_to_implement: List[str]# steps com keywords (ex.: "Given a POST request to...")

    # Contexto formatado (prontos para uso em prompts)
    lang_context: str            # descrição do ambiente para o LLM
    deps_context: str            # dependências disponíveis formatadas
    system_code_summary: str     # código-fonte do sistema (interfaces, types, etc.)
    build_file_summary: str      # conteúdo do package.json / pom.xml / Gemfile

    # Estratégia (do LLM)
    strategy: str                # instrução de alto nível para o UnifiedStepsAgent
    warnings: List[str]          # pitfalls detectados (ex.: "Use BeforeAll only with import")

    # Execução
    docker_commands: List[str]   # comandos para rodar os testes
    raw_snapshot: Dict           # snapshot original (preservado para referência)
```

---

### 4.4 Agente 2 — UnifiedStepsAgent

**Módulo:** `src/agents/unified_steps_agent.py`

**Definição:**  
Agente gerador de código que produz o arquivo completo de step definitions a partir do `ExecutionPlan`. Ele adapta prompts, regras de linguagem, imports, validações e prefill para JavaScript/TypeScript, Java e Ruby. Quando o modelo/provider suporta tools, usa tools de grounding do repositório antes de escrever código; quando não suporta, usa fallback controlado.

**Entradas:**
- `plan: ExecutionPlan` — plano de execução completo
- `rag_context: str | None` — exemplos recuperados quando RAG está habilitado

**Estratégia: tools + prefill quando possível**

O problema central é que modelos LLM tendem a inventar APIs ou alterar padrões de steps. A solução atual combina tools de navegação/símbolos/busca semântica, prefill quando `supports_prefill_assistant=True`, validação de cobertura/ambiguidade de steps, checagem de contaminação de linguagem e fallback relaxado quando o loop ReAct falha.

```
[SystemMessage(system_prompt)]
[HumanMessage(feature + steps + strategy + hints)]
[AIMessage(prefill)]           ← arquivo começa aqui (padrões travados)
         ↓
Modelo gera apenas a continuação (corpos dos steps)
```

**Processo para Node.js (TypeScript/JavaScript):**

```
Chamada 1 → LLM:
  Input:  feature + steps + "Retorne APENAS imports e variáveis globais"
  Output: bloco de imports (ex.: "import { Given, When, Then } from '@cucumber/cucumber';")

Build Prefill:
  prefill = imports_block
          + "\n\n"
          + keyword("'padrão exato do step 1'", async (params) => {")
          # Função aberta — sem fechar

Chamada 2 → LLM:
  Input:  [System, Human(feature+strategy+hints+step signatures restantes), AIMessage(prefill)]
  Output: continuação da função 1 + assinaturas e corpos dos steps 2..N

Arquivo final:
  prefill + continuation (truncado após último step completo)
```

**Processo para Java:**

```
Build Prefill Java:
  prefill = "package stepdefinitions;\n"
          + "import io.cucumber.java.en.*;\n\n"
          + "public class {ClassName} {\n\n"
          + "    @Given(\"{padrão exato do step 1}\")\n"
          + "    public void step1() throws Exception {"

Chamada → LLM: [System, Human(feature+hints+métodos restantes), AIMessage(prefill)]
Output: corpo do método 1 + métodos 2..N completos
```

**Processo para Ruby:**

```
Skeleton gerado deterministicamente:
  Given('{padrão 1}') do
    # TODO
  end

Chamada → LLM com skeleton completo para preenchimento
```

**Saída:**
- `str` — arquivo de step definitions completo e pronto para ser salvo em disco

**Funções auxiliares:**

| Função | Propósito |
|--------|-----------|
| `_step_keyword(step)` | Extrai keyword do step (Given/When/Then) |
| `_strip_keyword(step)` | Remove keyword, retorna apenas o padrão |
| `_build_prefill()` | Constrói a string de prefilling para Node.js |
| `_build_remaining_signatures()` | Lista de assinaturas restantes para guiar o modelo |
| `_has_docstring(step, feature)` | Detecta se o step usa DocString (parâmetro multiline) |
| `_truncate_after_last_complete_step()` | Remove repetições após o último step completo |

---

### 4.5 Etapa de Execução — Docker Runner

**Módulo:** `src/core/docker_runner.py`

**Definição:**  
Camada de execução responsável por rodar os testes do projeto em contêineres Docker isolados, capturar toda a saída (stdout + stderr) e retornar um resultado estruturado. Opera de forma independente de linguagem — executa os comandos exatamente como declarados no snapshot.

**Entradas:**
- `commands: List[str]` — comandos declarados no snapshot (ex.: `docker-compose up --abort-on-container-exit`)
- `cwd: str` — diretório de trabalho (raiz do snapshot)
- `timeout: int` — timeout em segundos (padrão: 600)

**Processo:**
1. Para cada comando, executa `subprocess.run(cmd, shell=True, cwd=cwd)`
2. Combina stdout + stderr em um log único
3. Aplica `strip_ansi()` para remover códigos de cor
4. Em caso de timeout → returncode = `-1`
5. Em caso de exceção → returncode = `-2`

**Saída:**
```python
{
    "returncode": int,   # 0=ok, -1=timeout, -2=erro, N=exit code do processo
    "full_log": str      # output completo sem ANSI codes
}
```

**`docker_prune()`:**  
Executa cleanup agressivo após cada snapshot: remove com `docker rm -f` todos os containers não preservados e depois limpa networks, imagens, volumes e builder cache órfãos. O container `brin-ai-redis-rag` é sempre preservado para manter o RAG ativo. Pode ser desativado com `--no-prune`.

---

### 4.6 Etapa de Validação — CucumberParser / tests_passed

**Módulo:** `src/utils/cucumber_parser.py`

**Definição:**  
Responsável por determinar se os testes foram aprovados a partir do output Docker. Implementa detecção de falsos positivos e falsos negativos comuns em Docker Compose/Cucumber.

**Entradas:**
- `docker_result: dict` — retorno do `run_docker()`

**Processo de Decisão (ordem de prioridade):**

```
1. returncode != 0?                         → FALHA (processo principal falhou)
2. Cucumber failed/undefined com contagem >0 → FALHA
3. `cucumber_metrics_passed(...)`            → PASSOU
4. Summary Cucumber verde textual            → PASSOU
5. "exited with code [1-9]" sem summary verde → FALHA
6. Marcadores de falha no log?               → FALHA
7. Nenhum indicador                          → PASSOU (conservador)
```

Observação atual: um summary Cucumber explicitamente verde prevalece sobre encerramento posterior de container auxiliar, por exemplo Selenium/serviços do Compose encerrados após o container de testes terminar.

**Marcadores de Falha (`_FAIL_MARKERS`):**
```python
"failing scenarios", "compilation error", "syntaxerror",
"referenceerror", "is not defined", "compilefailed",
"build failed", "loaderror", "undefined method",
"nomethoderror", "compile error", "cannot find module",
"error ts", "exited with code 1", "process exited with code"
```

**`parse_cucumber_output(output) → dict`:**  
Extrai métricas detalhadas do output Cucumber:
```python
{
    "scenarios": { "passed": int, "failed": int, "undefined": int, "total": int },
    "steps":     { "passed": int, "failed": int, "undefined": int, "total": int },
    "duration":  str
}
```

---

### 4.7 Etapa de Análise de Erros — ErrorAnalysis

**Módulo:** `src/core/error_analysis.py`

**Definição:**  
Analisa o log de falha do Docker e produz uma representação estruturada dos erros detectados, classificando-os por categoria, extraindo módulos faltantes e gerando hints acionáveis para os agentes de correção.

**Entradas:**
- `raw: str` — log completo do Docker (já sem ANSI)

**Categorias Detectadas por Regex:**

| Categoria | Pattern | Linguagem |
|-----------|---------|-----------|
| `missing_module` | `Cannot find module '(.+)'` | Node.js |
| `typescript_error` | `error TS\d+:` | TypeScript |
| `syntax_error` | `SyntaxError` | Node.js/Ruby |
| `reference_error` | `ReferenceError` | Node.js |
| `not_defined` | `(.+) is not defined` | Node.js |
| `type_error` | `TypeError` | Node.js |
| `undefined_steps` | `Undefined. Implement with snippet` | Cucumber |
| `java_missing_package` | `package (.+) does not exist` | Java |
| `java_missing_symbol` | `cannot find symbol` | Java |
| `ruby_missing_gem` | `cannot load such file -- (.+)` | Ruby |
| `ruby_method_error` | `NoMethodError: undefined method` | Ruby |
| `assertion_error` | `AssertionError` | Genérico |

**Saída — `ErrorAnalysis`:**
```python
ErrorAnalysis:
    raw: str                       # log original
    categories: Dict[str, List]    # {categoria: [matches]}
    hints: List[str]               # hints acionáveis (~100 chars cada)
    fixes: List[str]               # instruções de correção
    primary_category: str          # categoria de maior prioridade
    missing_modules: List[str]     # módulos/pacotes não encontrados
```

---

### 4.8 Acumulador de Erros — ErrorHistory

**Módulo:** `src/core/error_analysis.py`

**Definição:**  
Acumula o histórico completo de falhas de todas as tentativas anteriores de um snapshot. É o mecanismo que habilita o sistema a aprender com seus próprios erros — cada tentativa tem acesso ao contexto completo de tudo que já foi tentado e falhou.

**`AttemptRecord` (dataclass):**
```python
AttemptRecord:
    attempt: int         # número da tentativa (1, 2, 3...)
    phase: str           # "generation" | "correction" | "regeneration"
    code: str            # código gerado/corrigido nessa tentativa
    error_log: str       # log completo do Docker
    analysis: ErrorAnalysis  # análise estruturada dos erros
    elapsed_s: int       # tempo de execução em segundos
    timestamp: str       # ISO 8601
```

**`ErrorHistory`:**
```python
ErrorHistory:
    _records: List[AttemptRecord]   # todos os registros de falha
    _all_hints: List[str]           # hints únicos de todas as tentativas
    _all_missing_modules: List[str] # módulos inválidos acumulados

    # Métodos
    add(record)                     # registra nova falha
    attempt_count: int              # total de falhas
    all_hints: List[str]            # todos os hints únicos
    format_for_prompt(max_log_chars) → str  # para CorrectionAgent (com logs)
    format_hints_compact() → str            # hints compactos para geração/regeneração
```

**Uso do histórico:**
- **Local history:** Fresh por snapshot — acumula tentativas daquele snapshot
- **Repo history:** Persiste entre snapshots do mesmo repositório (memória cruzada)
- **Merged history:** `local_history + repo_history` → contexto máximo para o CorrectionAgent

---

### 4.9 Agente 3 — CorrectionAgent

**Módulo:** `src/agents/correction_agent.py`

**Definição:**  
Agente LLM especializado em receber código quebrado, o log de erros completo e o histórico acumulado de todas as tentativas anteriores, e produzir uma correção. Pode operar com JSON diff, SEARCH/REPLACE ou regeneração completa conforme a estratégia escolhida pelo pipeline.

**Entradas:**
- `plan: ExecutionPlan` — plano de execução (contexto do projeto)
- `current_code: str` — código que falhou
- `error_log: str` — output do Docker com os erros
- `error_history: ErrorHistory` — histórico completo de todas as falhas anteriores

**Processo:**

1. **Análise:** Parseia `error_log` via `ErrorAnalysis` para extrair erros estruturados
2. **Formatação de contexto:** Chama `error_history.format_for_prompt()` — inclui todos os erros anteriores, módulos inválidos e hints acumulados
3. **Prompt de correção:** Constrói prompt com código atual + análise do erro + histórico completo
4. **Tools de correção:** Usa error classification, patch scope, step coverage, language guard e ferramentas de repo quando o modelo suporta
5. **Chamada LLM:** Solicita JSON diffs, SEARCH/REPLACE ou arquivo completo corrigido
6. **Reranking/aplicação:** O pipeline ranqueia candidatos de patch por sinais locais e aplica o melhor candidato válido
7. **Fallback:** Se a correção incremental não é confiável, o pipeline tenta regeneração completa

**Regras enforçadas via system prompt:**
- Retornar o formato pedido pela estratégia ativa (`json_diff`, `search_replace` ou arquivo completo)
- Não repetir erros identificados no histórico
- Remover imports de módulos não instalados
- Nunca deixar steps sem implementação (`pending()`, `// TODO`)
- Usar APENAS dependências declaradas no `deps_context`

**Saída:**
- `str` ou patch estruturado — convertido pelo pipeline no arquivo final salvo em disco

---

### 4.10 Orquestrador — Pipeline

**Módulo:** `src/core/pipeline.py`

**Definição:**  
Componente central que coordena a execução sequencial dos três agentes, gerencia o loop de tentativas, detecta ciclos de erros e mantém a memória histórica entre snapshots do mesmo repositório.

**Inicialização:**
```python
Pipeline(
    planning_agent: PlanningAgent,
    generation_agent: UnifiedStepsAgent,
    correction_agent: CorrectionAgent,
    max_attempts: int = 4,
    docker_timeout: int = 600,
    llm_timeout: int = 300,
    dry_run: bool = False,
    use_rag: bool = False,
    correction_mode: str = "baseline_json_diff",
    generation_samples: int = 1,
)
```

**Método principal: `run(snapshot: dict) → dict`**

**Algoritmo completo:**

```
FASE 1 — PLANEJAMENTO:
  plan = planning_agent.plan(snapshot)
  Se falhar → retorna resultado de falha imediatamente

FASE 2 — LOOP DE TENTATIVAS (tentativa 1..max_attempts):

  Se tentativa == 1 OU force_regen == True:
    code = generation_agent.generate(plan, rag_context)
    phase = "generation" OU "regeneration"
  Senão:
    code = correction_agent.correct(plan, code, error_log, merged_history)
    phase = "correction"

  Salva code em target_file no disco

  Se dry_run:
    marca como sucesso → break

  docker_result = run_docker(docker_commands, cwd=snapshot_path, timeout)
  error_log = docker_result["full_log"]
  passed = tests_passed(docker_result)

  Se passed:
    sucesso → break
  Senão:
    analysis = ErrorAnalysis(error_log)
    record = AttemptRecord(tentativa, phase, code, error_log, analysis, ...)
    local_history.add(record)
    repo_history.add(record)
    merged_history = merge(local_history, repo_history)

    DETECÇÃO DE CICLO:
      Se analysis.primary_category == last_error_category:
        consecutive_same_error += 1
      Senão:
        consecutive_same_error = 1
        last_error_category = analysis.primary_category

      Se consecutive_same_error >= 2:
        force_regen = True   ← próxima tentativa: regeneração do zero

RETORNO:
  {
    "repository", "language", "success", "attempts",
    "final_code", "cucumber_metrics", "elapsed_s",
    "attempts_log", "error"
  }
```

**Memória entre snapshots e tentativas:**
```python
LangGraph store namespaceado por repositório
local_history_payload / repo_history_payload
best_attempt / best_code / best_cucumber_metrics
```
Permite que falhas em snapshots anteriores do mesmo repositório informem futuras gerações e que a melhor tentativa observável não seja perdida por regressões posteriores.

---

## 5. Contratos de Dados — Interfaces entre Etapas

```
Dataset (.jsonl)
    │
    │ List[dict] (snapshot bruto)
    ▼
PlanningAgent.plan()
    │
    │ ExecutionPlan
    ▼
UnifiedStepsAgent.generate() ──────────────────────► str (código gerado)
    │                                                      │
    │                                              salvo em target_file
    │                                                      │
    └─── [tentativas 2+] ◄── CorrectionAgent.correct() ◄──┤
                                        ▲                  │
                                        │              Docker + Parser
                                        │                  │
                                 ErrorHistory ◄─────── ErrorAnalysis
```

---

## 6. Decisões Arquiteturais

### 6.1 Tools, Prefill e Validação Local vs. Prompt Único

**Problema:** Modelos LLM podem ignorar instruções de padrões específicos, inventar APIs do projeto ou gerar código contaminado por outra linguagem.

**Solução:** Ao invés de depender só do prompt, o sistema usa tools para recuperar APIs reais, aplica prefill quando o provider suporta continuação por `AIMessage`, valida cobertura/ambiguidade dos steps e rejeita código com contaminação de linguagem antes do Docker.

**Resultado:** A geração fica mais ancorada no repositório real e o Docker recebe menos candidatos obviamente inválidos.

### 6.2 Detecção Dinâmica vs. Templates Fixos

**Problema:** Sistemas que fixam versões, runners ou frameworks se tornam obsoletos rapidamente e falham com projetos que usam variantes diferentes.

**Solução:** `ProjectInfo` lê os arquivos de configuração reais do repositório. O system prompt do agente é gerado dinamicamente com base no que foi detectado, não em valores pré-definidos.

### 6.3 ErrorHistory — Aprendizado por Acumulação

**Problema:** Sem memória entre tentativas, o agente de correção cometia os mesmos erros em ciclo.

**Solução:** `ErrorHistory` acumula registros completos de cada falha. O `CorrectionAgent` recebe o histórico formatado e tem acesso a: quais módulos já foram tentados e falharam, quais padrões de erro se repetiram, e o código exato de cada tentativa.

### 6.4 Detecção de Ciclo — force_regen

**Problema:** Quando o `CorrectionAgent` não consegue resolver um erro estrutural (ex.: wrong step pattern), o mesmo erro se repete indefinidamente a cada tentativa de correção.

**Solução:** O `Pipeline` rastreia a categoria de erro primária entre tentativas. Quando a mesma categoria aparece ≥ 2 vezes consecutivas, força uma regeneração completa via `UnifiedStepsAgent` ou troca a estratégia de correção, em vez de continuar tentando corrigir código fundamentalmente errado.

### 6.5 Detecção de Falsos Positivos

**Problema:** Docker pode retornar sinais ambíguos: exit code 0 com erro textual, ou summary Cucumber verde seguido por container auxiliar encerrando com código não-zero.

**Solução:** `tests_passed()` prioriza falha explícita do processo principal, falhas/undefined positivos no Cucumber e, em seguida, sucesso Cucumber verde. Só depois considera exit code não-zero de containers auxiliares e marcadores genéricos de falha.

---

## 7. Tecnologias Utilizadas

| Componente | Tecnologia | Versão |
|-----------|------------|--------|
| LLM padrão | OpenRouter (`openai/gpt-5-mini`) | `langchain-openrouter>=0.2.3` |
| LLMs opcionais | Ollama e Gemini | `langchain-ollama`, `google-genai` |
| Orquestração LLM | LangChain + LangGraph | `langgraph>=1.0.0` |
| Comunicação LLM | ChatOpenRouter / ChatOllama / ChatGemini | — |
| Agentes LLM | `langchain.agents.create_agent` | — |
| Execução de testes | Docker + Docker Compose | — |
| Parsing BDD | Regex sobre output Cucumber | — |
| Validação de dados | Pydantic v2 | ≥ 2.9.2 |
| CLI | argparse (stdlib) | — |
| Logging | Python `logging` (file + console) | — |
| Linguagem | Python | ≥ 3.10 |

---

## 8. Diagrama de Classes Simplificado

```
┌──────────────┐    plan()    ┌──────────────┐
│PlanningAgent │─────────────►│ExecutionPlan │
│              │              │ repository   │
│ plan()       │              │ language     │
│ _ask_strategy│              │ steps_to_... │
└──────┬───────┘              │ lang_context │
       │                      │ deps_context │
       │ uses                 │ strategy     │
       ▼                      │ project_info ├──►ProjectInfo
┌──────────────┐              └──────┬───────┘
│ ProjectInfo  │                     │
│ is_typescript│              ┌──────▼────────┐   generate()  ┌──────────┐
│ declared_deps│              │ UnifiedStepsAg│──────────────►│  str     │
│ build_tool   │              │               │               │ (código) │
└──────────────┘              │ _build_prefill│               └──────────┘
                              │ _truncate...  │
                              └──────┬────────┘
                                     │ uses
                              ┌──────▼──────────┐
                              │  ErrorHistory   │   correct()  ┌──────────┐
                              │  _records[]     │◄─────────────┤Correction│
                              │  format_prompt()│              │  Agent   │
                              └──────┬──────────┘              └──────────┘
                                     │ contains
                              ┌──────▼──────────┐
                              │  AttemptRecord  │
                              │  attempt: int   │
                              │  phase: str     │
                              │  code: str      │
                              │  analysis: ...  │
                              └─────────────────┘
```

---

## 9. Métricas e Saída Final

O arquivo `agent_results.json` contém um registro por snapshot:

```json
{
  "repository": "org_repo",
  "language": "nodejs",
  "success": true,
  "attempts": 2,
  "final_code": "import { Given, When, Then } from '@cucumber/cucumber';\n...",
  "cucumber_metrics": {
    "scenarios": { "passed": 1, "failed": 0, "undefined": 0, "total": 1 },
    "steps":     { "passed": 5, "failed": 0, "undefined": 0, "total": 5 },
    "duration": "0m12.345s"
  },
  "elapsed_s": 206,
  "attempts_log": [
    {
      "attempt": 1,
      "phase": "generation",
      "passed": false,
      "primary_error": "missing_module",
      "elapsed_s": 95
    },
    {
      "attempt": 2,
      "phase": "correction",
      "passed": true,
      "elapsed_s": 111
    }
  ],
  "error": null
}
```

Arquivos adicionais gerados pela CLI:

- `*_summary.json`: contagem de execuções, sucesso/falha e custo LLM agregado
- `*_metrics.csv`: CSV baseline-compatible com custos, tool traces, RAG e veredito
- `*_tool_traces.json`: telemetria de tools por estágio/tentativa
- `output/trajectories/`: replay, metadados e código por tentativa

**Sumário impresso ao final:**
- Total de execuções processadas
- Taxa de sucesso (%)
- Cenários/steps Cucumber aprovados nas execuções bem-sucedidas e na última tentativa observável
- Tempo total de execução
- Custo LLM agregado e por modelo/família quando aplicável

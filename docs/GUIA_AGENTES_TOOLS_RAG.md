# BrinAI - Guia Completo de Agentes, Tools, Memoria e RAG

> Este documento explica, de forma didatica mas fiel ao codigo atual, como o BrinAI funciona por dentro.
> O foco aqui e responder:
> - qual e o papel de cada agente
> - qual prompt cada agente recebe
> - qual saida cada agente produz
> - quais tools cada agente usa
> - como a memoria funciona
> - como o RAG e construido, armazenado e usado

---

## 1. Figura-base da arquitetura

![Figura 6-9 adaptada para o BrinAI](./brinai_fig6_9_fiel.svg)

Essa figura representa a ideia geral do loop agentico do BrinAI inspirada na Figura 6-9 do livro *AI Engineering*.

Leitura pratica da figura no codigo:

- `Planner` = `PlanningAgent`
- `Executor` = `UnifiedStepsAgent` na geracao inicial e `CorrectionAgent` na fase de reparo
- `Evaluator` = principalmente `Pipeline`, `pre_execution_gate`, `ErrorAnalysis`, `patch_reranker` e a execucao real em Docker
- `Tools` = tools deterministicas do projeto, RAG, validadores locais e Docker
- `Tool outputs` = logs de Docker, saida do Cucumber, sinais do gate local, telemetria de tools, ranking de patches
- `Finish` = quando o codigo passa no fluxo ou quando o limite de tentativas e atingido

Observacao importante:

- a figura sugere que o RAG alimenta todo o loop
- no codigo atual, o RAG e usado diretamente na geracao inicial e na correcao
- existe `build_for_planning()` no RAG, mas hoje o `PlanningAgent` nao recebe contexto RAG diretamente

---

## 2. Visao geral do fluxo ponta a ponta

O BrinAI recebe um snapshot de repositorio com:

- identificacao do repositorio
- linguagem
- caminho do snapshot
- conteudo do `.feature`
- nome do scenario alvo
- arquivo(s) de step definitions
- arquivos de codigo do sistema
- comandos Docker para executar os testes

Fluxo completo:

1. `main.py` carrega o snapshot.
2. `Pipeline.run()` cria um workflow LangGraph com os nos `plan`, `run_attempt` e `finish`.
3. O `PlanningAgent` transforma o snapshot bruto em um `ExecutionPlan`.
4. O `Pipeline` injeta memoria de repositorio no plano e detecta o dominio da feature para o RAG.
5. Na primeira tentativa, o `UnifiedStepsAgent` gera o arquivo completo.
6. O codigo gerado passa pelo `pre_execution_gate`.
7. Se o gate bloquear, o Docker nem roda e o erro ja volta para o loop de correcao.
8. Se o gate aprovar, o `Pipeline` grava o arquivo e executa os comandos Docker.
9. O resultado real da execucao e analisado por `ErrorAnalysis`.
10. Se falhar, o `CorrectionAgent` tenta corrigir usando uma ou mais estrategias.
11. O `patch_reranker` escolhe o melhor candidato entre os patches/arquivos produzidos.
12. O loop repete ate sucesso ou `max_attempts`.

Em resumo:

- o `PlanningAgent` decide *como atacar o problema*
- o `UnifiedStepsAgent` tenta *gerar o codigo certo*
- o `CorrectionAgent` tenta *consertar o que quebrou*
- o `Pipeline` decide *quem roda, quando roda e se vale continuar*

---

## 3. Mapeamento rapido dos principais componentes

| Componente | Arquivo principal | Papel |
|---|---|---|
| Entrada | `src/main.py` | Carrega dataset e dispara o pipeline |
| Orquestrador | `src/core/pipeline.py` | Controla planejamento, geracao, validacao, correcao e persistencia |
| Planejamento | `src/agents/planning_agent.py` | Gera `ExecutionPlan` |
| Geracao | `src/agents/unified_steps_agent.py` | Gera step definitions completas |
| Compatibilidade de geracao | `src/agents/steps_agent.py` | Encapsula o agente unificado e aplica patches |
| Correcao | `src/agents/correction_agent.py` | Gera patches ou regenera o arquivo |
| Tools | `src/agents/project_tools.py` | Tools deterministicas usadas nos prompts |
| Runtime de tools | `src/agents/tool_runtime.py` | Executa tools com timeout e telemetria |
| Base comum dos agentes | `src/agents/base_agent.py` | Memoria conversacional opcional, runtime LangGraph e observabilidade |
| Gate local | `src/core/pre_execution_gate.py` | Valida antes do Docker |
| Analise de erro | `src/core/error_analysis.py` | Estrutura logs e mantem historico |
| Contexto local do repo | `src/core/project_info.py`, `src/core/project_analyzer.py`, `src/core/codebase_context.py` | Detecta linguagem, libs, helpers e exemplos do projeto |
| RAG | `src/rag/*.py` | Recupera exemplos parecidos para geracao/correcao |

---

## 4. O dado central do sistema: `ExecutionPlan`

O `ExecutionPlan` e a estrutura que conecta os agentes.

Ele contem:

- identificacao do repositorio e da linguagem
- caminho do arquivo alvo
- conteudo da feature completa
- nome do scenario alvo
- lista exata de steps a implementar
- contexto de linguagem e dependencias
- resumo do codigo do sistema
- estrategia e warnings produzidos pelo `PlanningAgent`
- comandos Docker
- contexto de memoria do repositorio
- contexto local do codebase
- flag de RAG habilitado

Na pratica, ele e o "contrato" do loop:

- o `PlanningAgent` cria
- o `UnifiedStepsAgent` gera a partir dele
- o `CorrectionAgent` corrige a partir dele
- o `Pipeline` registra, serializa e reutiliza esse plano entre tentativas

---

## 5. Agente 1 - `PlanningAgent`

### 5.1 Papel

O `PlanningAgent` nao gera codigo.

Ele faz duas coisas:

1. concentra toda a leitura do snapshot bruto
2. produz um plano estruturado com estrategia e riscos

O trabalho pesado de contexto e deterministico:

- detectar linguagem, runtime e build tool
- descobrir dependencias
- extrair os steps do scenario
- resumir codigo do sistema
- buscar exemplos locais do projeto

O LLM entra so para duas decisoes:

- escrever a estrategia de implementacao
- listar armadilhas especificas do projeto

### 5.2 Passo a passo

1. Le o snapshot recebido pelo pipeline.
2. Instancia `ProjectInfo` para detectar ambiente real do projeto.
3. Resolve o arquivo alvo de step definitions.
4. Roda `analyze_project()` para descobrir imports comuns, helpers, cliente HTTP e biblioteca de assertions.
5. Extrai os steps com `extract_scenario_steps()`.
6. Monta:
   - `lang_context`
   - `deps_context`
   - `system_code_summary`
   - `build_file_summary`
   - `codebase_context`
7. Executa tools de planejamento para enriquecer o prompt.
8. Envia um prompt curto para o LLM pedindo apenas JSON.
9. Construi o `ExecutionPlan`.

### 5.3 System prompt

Prompt exato usado no codigo:

```text
You are a BDD planning assistant.

The user message already contains all context.
Analyze it directly and return only valid JSON with:
- "strategy": concise implementation approach (1-2 sentences)
- "warnings": project-specific pitfalls (array of strings)

Never ask for more context. No markdown or extra prose.
```

### 5.4 Estrutura do user prompt

O user prompt do `PlanningAgent` nao e um template unico curto; ele e montado dinamicamente com:

- contexto da linguagem
- dependencias detectadas
- resumo do codigo do sistema
- conhecimento do projeto (`ProjectKnowledge`)
- exemplos locais do codebase
- insights das tools de planejamento
- feature completa
- scenario alvo
- steps exatos a implementar

Em outras palavras, o LLM recebe praticamente um "dossie" do projeto e devolve somente:

```json
{
  "strategy": "....",
  "warnings": ["...", "..."]
}
```

### 5.5 Saida

O LLM devolve JSON simples.

O agente transforma isso em `ExecutionPlan`, que inclui:

- estrategia
- warnings
- steps exatos
- target file
- contexto tecnico do projeto

### 5.6 Tools que ele usa

Tools disponiveis ao `PlanningAgent`:

- `extract_scenario_steps_tool`
- `dependency_resolution_tool`
- `project_step_examples_tool`
- `focal_context_tool`
- `assertion_plan_tool`

Selecao automatica:

- sempre usa `extract_scenario_steps_tool`
- sempre usa `dependency_resolution_tool`
- usa `project_step_examples_tool` se houver steps
- usa `focal_context_tool` se houver resumo util de codigo do sistema
- usa `assertion_plan_tool` quando os steps parecem conter verificacoes/assertions

### 5.7 Memoria

O `PlanningAgent` nao usa memoria conversacional por padrao.

Mas o `Pipeline` injeta depois no `ExecutionPlan` uma memoria de repositorio:

- `plan.memory_context`

Essa memoria vem do historico de falhas daquele repositorio e sera usada pelos agentes seguintes.

---

## 6. Agente 2 - `UnifiedStepsAgent`

### 6.1 Papel

Esse e o agente principal de geracao.

Ele gera um arquivo completo de step definitions em:

- TypeScript
- JavaScript
- Ruby
- Java

Mesmo quando o pipeline fala em "agente especializado", o `LanguageRouter` hoje retorna o mesmo `UnifiedStepsAgent`, so que com a linguagem detectada e validada.

### 6.2 Passo a passo

1. Normaliza a linguagem alvo.
2. Extrai dependencias do projeto.
3. Detecta:
   - biblioteca HTTP preferencial
   - biblioteca de assertions preferencial
4. Monta um `system_prompt` adaptado por linguagem.
5. Monta um `user_prompt` com todo o contexto do projeto.
6. Monta um `prefill` inicial com imports, requires, `package`, classe Java etc.
7. Opcionalmente injeta contexto RAG.
8. Chama o LLM.
9. Limpa a resposta e extrai codigo.
10. Verifica:
   - se a resposta nao e conversacional
   - se nao tem fences ou marcadores
   - se o arquivo nao parece truncado
   - se todos os steps foram cobertos
   - se nao criou ambiguidade entre steps
11. Se falhar, tenta novamente com mensagens de reforco.
12. Se ainda falhar, o `StepsAgent` de compatibilidade faz um fallback relaxado.

### 6.3 System prompt

O prompt base do gerador e:

```text
You generate one complete {language_display} Cucumber step-definition file.

Goal:
- Produce executable {language_display} code
- Implement every requested step pattern exactly
- Prefer simple, local, syntactically safe code

Rules:
- Return code only
- No markdown fences and no code markers
- No placeholders, no TODO, no pending/undefined stubs
- Do not explain the code
- Do not invent libraries outside the allowed dependencies
- Keep imports minimal and valid
- Close all strings, brackets, blocks, and statements
- Prefer the project's detected HTTP and assertion libraries
- Reuse parameterized steps only when they genuinely cover multiple requested steps
- Avoid overlapping step definitions; each concrete feature step must resolve to exactly one implementation

Language checklist:
{language_specific_rules}

{dependencies_context}
```

Depois ele injeta regras especificas para:

- TypeScript
- JavaScript
- Ruby
- Java

### 6.4 Estrutura do user prompt

O user prompt do gerador contem, nesta ordem:

1. tarefa: escrever o arquivo completo
2. nome do scenario
3. biblioteca HTTP preferida
4. biblioteca de assertion preferida
5. lista exata de steps a implementar
6. hard constraints
7. target file
8. nome da classe Java e package, se necessario
9. estrategia do `PlanningAgent`
10. warnings do `PlanningAgent`
11. contexto de linguagem
12. dependencias
13. conhecimento do projeto
14. exemplos locais do codebase
15. memoria do repositorio
16. insights das tools
17. resumo do codigo do sistema
18. contexto RAG, se habilitado
19. feature completa

### 6.5 Prefill

O `prefill` e uma das pecas mais importantes do BrinAI.

Ele prepara o inicio do arquivo antes do modelo completar o resto.

Exemplos do que entra no prefill:

- `import { Given, When, Then } ...` em TS/JS
- `require 'net/http'` e `require 'json'` em Ruby
- `package ...;`, imports e `public class ... {` em Java

Isso guia o modelo a continuar um arquivo valido, em vez de inventar uma estrutura arbitraria.

### 6.6 Saida

A saida sempre deve ser:

- o arquivo completo
- em codigo bruto
- sem markdown
- sem texto explicativo

### 6.7 Tools que ele usa

Tools disponiveis ao `UnifiedStepsAgent`:

- `extract_scenario_steps_tool`
- `dependency_resolution_tool`
- `project_step_examples_tool`
- `focal_context_tool`
- `assertion_plan_tool`
- `language_guard_tool`

Selecao automatica:

- herda a selecao do `PlanningAgent`
- adiciona `language_guard_tool` quando existe risco de contaminacao de linguagem

### 6.8 Relacao com `StepsAgent`

`src/agents/steps_agent.py` hoje e uma camada de compatibilidade.

Ele faz duas coisas:

- delega geracao ao `UnifiedStepsAgent`
- aplica patches do `CorrectionAgent`

Tambem existe um fallback mais relaxado no `StepsAgent` caso a geracao unificada falhe repetidamente.

---

## 7. Agente 3 - `CorrectionAgent`

### 7.1 Papel

O `CorrectionAgent` entra depois que existe codigo falhando.

Ele pode trabalhar de tres formas:

1. `SEARCH/REPLACE`
2. `JSON diff`
3. `full regeneration`

O `Pipeline` escolhe qual estrategia tentar com base:

- na categoria do erro
- no suporte do modelo a JSON mode
- no modo de correcao configurado

### 7.2 Passo a passo

1. Recebe:
   - `ExecutionPlan`
   - codigo atual
   - log de erro
   - historico acumulado de falhas
2. Roda `ErrorAnalysis` sobre o log.
3. Extrai:
   - categoria principal
   - modulos proibidos
   - hints e fixes
4. Executa tools de correcao para montar um prompt cirurgico.
5. Tenta uma ou mais estrategias.
6. Entrega patches ou arquivo completo.
7. O `Pipeline` aplica, valida e ranqueia os candidatos.

### 7.3 Prompts usados

#### A. Prompt para arquivo completo corrigido

```text
You fix one broken {language} Cucumber step-definition file.

Rules:
- Preserve working code when possible
- Fix syntax first, then step-matching/runtime issues
- Return the complete corrected file
- Return raw code only, with no markdown fences and no code markers
- No placeholders, no TODO, no pending/undefined stubs
- Use only libraries available in the project
- Do not explain the code
```

#### B. Prompt para JSON diffs

```text
Generate structured JSON patches for broken {language} Cucumber step-definition code.

Output: valid JSON array only. Each item must contain:
- operation: "replace" | "insert" | "delete" | "append"
- old_code: exact code to find (null for insert/append)
- new_code: replacement code (null for delete)
- reason: brief explanation
- context_before: optional line before match
- context_after: optional line after match
```

#### C. Prompt para SEARCH/REPLACE

```text
Produce only SEARCH/REPLACE edits for a {language} Cucumber step-definition file.

Return one or more blocks exactly in this format:
<<<<<<< SEARCH
exact old code snippet
=======
new replacement code snippet
>>>>>>> REPLACE
```

### 7.4 Estrutura do prompt de correcao

O prompt de correcao recebe blocos bem ricos:

- scenario
- linguagem
- target file
- nome da classe/package em Java, se necessario
- estrategia do plano original
- warnings e conhecimento do projeto
- steps que precisam continuar implementados
- arquivo atual com estatisticas e trechos relevantes
- analise estruturada do erro
- modulos proibidos
- recorte do log recente
- resumo deduplicado do historico de tentativas
- feature completa
- contexto do codigo do sistema
- insights das tools
- contexto RAG, se habilitado

### 7.5 Saidas possiveis

O `CorrectionAgent` pode devolver:

- lista de `SearchReplaceEdit`
- lista de `CodeDiff`
- arquivo completo corrigido

Quem decide qual dessas saidas sera usada e o `Pipeline`.

### 7.6 Tools que ele usa

Tools disponiveis ao `CorrectionAgent`:

- `error_classification_tool`
- `patch_scope_tool`
- `step_coverage_tool`
- `project_step_examples_tool`
- `focal_context_tool`
- `assertion_plan_tool`
- `language_guard_tool`

Selecao automatica:

- sempre usa `error_classification_tool`
- sempre usa `patch_scope_tool`
- usa `step_coverage_tool` quando ha steps esperados e codigo atual
- usa `project_step_examples_tool` quando ha steps
- usa `focal_context_tool` quando ha codigo do sistema util
- usa `assertion_plan_tool` quando os steps parecem de verificacao
- usa `language_guard_tool` quando o erro ou o codigo sugerem mistura de linguagens

### 7.7 Memoria

Aqui existe um detalhe importante.

O `CorrectionAgent` e criado com `use_memory=True`, entao ele possui:

- buffer simples de conversacao
- checkpointer LangGraph

Mas, no fluxo real de correcao, ele usa chamadas stateless e limpa o contexto conversacional efemero antes de invocar o LLM.

Por que?

- porque a memoria mais importante aqui nao e "conversacional"
- e a memoria operacional de falhas: `ErrorHistory`

Entao, na pratica, a memoria efetiva da correcao vem de:

- `local_history` da execucao atual
- `repo_history` persistido para o repositorio
- `merged_history` montado pelo `Pipeline`

---

## 8. Tools do BrinAI, uma por uma

As tools ficam em `src/agents/project_tools.py`.

Elas sao deterministicas: nao dependem de LLM para produzir o resultado.

### 8.1 `extract_scenario_steps_tool`

Funcao:

- extrai os steps exatos do scenario alvo dentro do `.feature`

Entrada:

- `feature_content`
- `scenario_name`

Saida:

```json
{
  "scenario_name": "...",
  "steps_count": 3,
  "steps": ["Given ...", "When ...", "Then ..."]
}
```

Uso:

- planejamento
- geracao

### 8.2 `dependency_resolution_tool`

Funcao:

- resume as dependencias detectadas
- sugere candidatos para HTTP e assertions

Entrada:

- `language`
- `deps_context`

Saida:

```json
{
  "language": "ruby",
  "dependencies_detected": ["cucumber", "rspec", "httparty"],
  "http_candidates": ["httparty"],
  "assertion_candidates": ["rspec"]
}
```

Uso:

- planejamento
- geracao

### 8.3 `project_step_examples_tool`

Funcao:

- procura outros step definitions do projeto
- exclui o arquivo alvo para nao vazar o ground truth
- resume estilo local, assinaturas comuns e exemplos uteis

Entrada:

- `repo_path`
- `target_file`
- `language`
- `feature_content`
- `scenario_name`
- `max_examples`

Saida:

- linguagem
- termos do scenario
- quantidade de exemplos
- `style_hints`
- `common_signature_lines`
- `examples`
- exemplos de suporte/hooks

Uso:

- planejamento
- geracao
- correcao

### 8.4 `focal_context_tool`

Funcao:

- extrai o contexto mais relevante do codigo do sistema
- filtra linhas que tem alta relacao com os termos do scenario

Entrada:

- `feature_content`
- `scenario_name`
- `system_code_summary`
- `max_snippets`

Saida:

- termos do scenario
- linhas que deram match
- rotas encontradas
- identificadores encontrados
- `concise_context`

Uso:

- planejamento
- geracao
- correcao

### 8.5 `assertion_plan_tool`

Funcao:

- separa os steps em setup, acao e verificacao
- infere quais assertions sao mais provaveis

Entrada:

- `steps`
- `language`
- `assertion_library`

Saida:

- `setup_steps`
- `action_steps`
- `assertion_steps`
- `setup_hints`
- `action_hints`
- `inferred_oracles`
- `recommended_patterns`

Uso:

- planejamento
- geracao
- correcao

### 8.6 `language_guard_tool`

Funcao:

- detecta se o codigo parece estar na linguagem errada
- tambem aponta problemas de sintaxe/contaminacao

Entrada:

- `code`
- `expected_language`

Saida:

- `valid`
- `summary`
- lista de erros
- lista de warnings

Uso:

- geracao
- correcao

### 8.7 `error_classification_tool`

Funcao:

- roda `ErrorAnalysis` e devolve a classificacao do erro

Entrada:

- `error_log`

Saida:

- `primary_category`
- `missing_modules`
- `hints`
- `fixes`

Uso:

- correcao

### 8.8 `step_coverage_tool`

Funcao:

- mede se os steps esperados realmente ficaram cobertos no codigo
- detecta ambiguidade e duplicacao de patterns

Entrada:

- `expected_steps`
- `code`
- `language`

Saida:

- steps esperados
- steps cobertos
- patterns extraidos
- `missing_steps`
- `ambiguous_step_count`
- `duplicate_pattern_count`
- proxima acao recomendada

Uso:

- correcao

### 8.9 `patch_scope_tool`

Funcao:

- recorta um trecho do arquivo perto da linha do erro
- ajuda o LLM a editar so a area necessaria

Entrada:

- `current_code`
- `error_log`
- `radius_lines`

Saida:

- `line_hint`
- `scope_start_line`
- `scope_end_line`
- `scope`

Uso:

- correcao

---

## 9. Como as tools sao executadas de verdade

As tools nao sao apenas "citadas" no prompt. O runtime delas e observavel.

Camadas envolvidas:

- `BaseAgent`
- `tool_runtime.py`

Modos de execucao:

1. `native tools`
   - quando o modelo suporta tool calling nativo
2. `deterministic_prompt_context`
   - quando o proprio agente chama a tool antes e embute o resultado no prompt
3. `text fallback`
   - quando o modelo nao suporta tools e emite tool calls em JSON textual

O runtime registra:

- nome da tool
- sucesso/falha
- latencia
- tamanho do payload
- modo de execucao

Isso vai para:

- `tool_runtime_events`
- `prompt_artifacts`
- `llm_trace`

---

## 10. Evaluator, gate, Docker e "tool outputs"

Na figura, a caixa `Evaluator` e a regiao mais espalhada do sistema.

No codigo atual, ela e formada por varios componentes.

### 10.1 `pre_execution_gate`

Fica em `src/core/pre_execution_gate.py`.

Ele roda antes do Docker e decide se vale a pena gastar uma tentativa real.

Checagens principais:

- sintaxe
- compatibilidade com a linguagem
- cobertura dos steps
- validacoes locais especificas

Se falhar, o Docker e pulado.

Isso economiza:

- tempo
- custo
- tentativas desperdicadas com codigo obviamente invalido

### 10.2 `run_docker()`

Se o gate aprova, o `Pipeline` executa os comandos Docker do snapshot.

O Docker e a fonte da verdade de execucao real:

- compila
- roda os testes
- devolve logs reais

### 10.3 `ErrorAnalysis`

Ele transforma um log cru em sinais estruturados.

Categorias reconhecidas incluem, por exemplo:

- missing module
- syntax error
- undefined steps
- reference error
- assertion error
- connection refused
- timeout
- erros Java, Ruby e Python

### 10.4 `ErrorHistory`

Ele guarda todas as tentativas falhas com:

- codigo gerado
- log completo
- analise estruturada
- estrategia usada
- motivo da falha
- blocker principal

O historico tambem:

- deduplica erros repetidos
- acumula modulos proibidos
- resume licoes aprendidas

### 10.5 `patch_reranker`

Quando o `CorrectionAgent` produz varios candidatos, o `patch_reranker` escolhe o melhor.

Ele considera:

- similaridade com o codigo anterior
- impacto da mudanca
- cobertura de steps
- validacao local
- sinais do erro atual

### 10.6 Saidas observadas pelo evaluator

As saidas praticas dessa camada sao:

- logs de Docker
- saida do Cucumber
- erros de sintaxe/linguagem
- cobertura de steps
- ranking de patches
- historico de tentativas

Esses sao os "tool outputs" mais importantes da figura.

---

## 11. Memoria do BrinAI

O BrinAI tem mais de um tipo de memoria.

### 11.1 Memoria conversacional simples

Implementada em `BaseAgent.SimpleMemory`.

Caracteristicas:

- buffer curto em memoria
- guarda pares usuario/assistente
- limite de mensagens

Uso real:

- opcional
- hoje pouco relevante para o fluxo principal

### 11.2 Checkpointer LangGraph do agente

Cada `BaseAgent` pode ter:

- `InMemorySaver`
- `thread_id` proprio

Isso permite manter estado agentico por thread.

### 11.3 Memoria operacional de falhas

Essa e a memoria mais importante do sistema.

Ela vem de:

- `ErrorHistory` local da execucao atual
- `repo_history` salvo no `InMemoryStore` do workflow
- `merged_history` que junta os dois

E ela alimenta:

- `plan.memory_context`
- prompts do `CorrectionAgent`
- decisao de evitar modulos proibidos
- deteccao de repeticao de erro

### 11.4 Memoria de repositorio

O `Pipeline` usa um namespace por repositorio no store do LangGraph.

Isso significa que, durante a mesma execucao do processo, falhas de snapshots anteriores do mesmo repo podem ensinar algo para snapshots futuros do mesmo repo.

Ponto importante de precisao:

- hoje esse store e `InMemoryStore`
- entao essa memoria de repositorio nao e um banco persistente em disco
- se o processo terminar, essa memoria some

Quem vira artefato duravel hoje e a trilha de execucao salva por `TrajectorySaver`, nao o `repo_history` do loop online.

### 11.5 Deteccao de ciclos

Se a mesma categoria de erro se repete em sequencia, o pipeline para de insistir no mesmo tipo de correcao e pode forcar:

- regeneracao completa

### 11.6 `CodeMemory`

Existe ainda `src/core/code_memory.py`, que foi pensado para armazenar codigos bem-sucedidos.

Ponto importante:

- esse modulo existe
- mas nao esta integrado ao loop online principal hoje

Entao, a memoria efetivamente usada na execucao atual e a memoria de falhas, nao a memoria de sucessos.

---

## 12. Observabilidade e trilha de execucao

O BrinAI tambem guarda "memoria de auditoria".

Principais artefatos:

- `prompt_artifacts`
- `llm_trace`
- telemetria de tools
- `attempts_log`
- trajetorias salvas por `TrajectorySaver`

Isso permite estudar:

- qual prompt foi enviado
- qual tool foi usada
- qual estrategia venceu
- em que tentativa o sistema acertou

---

## 13. Como o RAG e construido

Agora a parte do RAG em detalhe.

### 13.1 Objetivo do RAG no BrinAI

O RAG existe para dar ao modelo exemplos reais de step definitions parecidas antes de:

- gerar um arquivo novo
- corrigir um arquivo quebrado

Ele nao substitui o loop agentico.

Ele so adiciona contexto recuperado.

### 13.2 Componentes do RAG

| Componente | Arquivo | Funcao |
|---|---|---|
| Loader do dataset | `src/rag/rag_system.py` | Le o `RAGDataset.jsonl` |
| Chunker BDD | `src/rag/bdd_chunker.py` | Divide 1 step = 1 chunk |
| Embeddings | `src/rag/embeddings.py` | Gera embeddings com `all-MiniLM-L6-v2` |
| Banco vetorial | `src/rag/vector_store.py` | Guarda chunks no Redis |
| Retriever basico | `src/rag/retriever.py` | Busca semantica simples |
| Retriever hibrido | `src/rag/hybrid_retriever.py` | Combina semantic + keyword + metadata |
| Builder de contexto | `src/rag/context_builder.py` | Formata os exemplos para o prompt |
| Orquestrador | `src/rag/rag_manager.py` | Interface usada pelo pipeline |

### 13.3 Formato do dataset

O loader exige pelo menos estes campos por entrada:

- `repository`
- `language`
- `feature_content`
- `step_definitions_content`

Cada linha do dataset representa um exemplo aproveitavel para aprendizado por recuperacao.

### 13.4 Chunking: 1 step = 1 chunk

O BrinAI nao divide o codigo em blocos arbitrarios.

Ele tenta preservar a unidade semantica do BDD:

- um step definition completo vira um chunk

O `BDDStepChunker`:

1. parseia o arquivo de steps por linguagem
2. extrai cada `Given`, `When`, `Then`, `And`, `But`
3. encontra contexto correspondente no `.feature`
4. infere o dominio
5. cria um chunk com metadados ricos

### 13.5 Metadados salvos em cada chunk

Cada chunk de step definition pode carregar:

- `content`
- `language`
- `chunk_type`
- `repository`
- `source_file`
- `chunk_index`
- `feature_name`
- `scenario_name`
- `feature_text`
- `domain`
- `step_type`
- `step_pattern`
- `step_keywords`
- `feature_context`
- `dependencies`
- `assertion_lib`
- `interaction_type`
- `searchable_text`

Esses metadados sao essenciais para a busca hibrida.

### 13.6 Embeddings

O RAG usa:

- `sentence-transformers`
- modelo `all-MiniLM-L6-v2`
- embeddings normalizados
- dimensao `384`

Vantagem:

- rapido
- leve
- suficiente para comparar semantica de features e steps

### 13.7 O banco vetorial

O "banco" do RAG e um Redis Stack com RediSearch.

Classe principal:

- `RedisVectorStore`

Configuracao padrao:

- `redis://localhost:6379`
- indice `brin_ai_rag_index`
- dimensao `384`
- metrica `COSINE`
- indexacao vetorial `HNSW`

Campos principais do indice:

- `content`
- `language`
- `chunk_type`
- `repository`
- `file_path`
- `feature_name`
- `scenario_name`
- `feature_text`
- `domain`
- `embedding`

Em outras palavras, o banco vetorial guarda:

- o codigo do step
- os metadados do contexto BDD
- o vetor numerico do chunk

### 13.8 Como o banco e populado

Script principal:

- `scripts/populate_rag.py`

Passos do script:

1. verifica conexao com Redis
2. carrega o dataset
3. cria o `BDDStepChunker`
4. cria o `EmbeddingGenerator`
5. conecta ao `RedisVectorStore`
6. gera os chunks
7. gera embeddings para cada chunk
8. cria o indice, se necessario
9. salva tudo no Redis
10. faz uma busca de teste para validar

### 13.9 Como a busca funciona na geracao

Na geracao inicial, o pipeline faz:

1. infere o dominio da feature com `infer_domain_from_feature()`
2. chama `RAGManager.get_context_for_step_generation()`
3. o manager usa `HybridBDDRetriever.retrieve_feature_aware()`

O fluxo do retriever hibrido na geracao e:

1. gera embedding da feature completa
2. faz busca vetorial com over-retrieval
3. aplica filtro por linguagem
4. aplica filtro por dominio
5. agrupa chunks por `feature_name`
6. calcula score por feature
7. reordena cada chunk combinando:
   - score do step
   - score da feature
8. devolve top-k

Depois o `RAGContextBuilder` formata esses exemplos e entrega um bloco de texto que entra no prompt do `UnifiedStepsAgent`.

### 13.9.1 Como os pesos do modelo hibrido funcionam

Aqui existe um detalhe importante: no BrinAI atual ha duas ideias de "peso" dentro do RAG.

#### Camada 1: score hibrido geral do `HybridBDDRetriever`

Na construcao do retriever, o `RAGManager` passa:

- `semantic_weight = 0.6`
- `keyword_weight = 0.3`
- `metadata_weight = 0.1`

Esses pesos sao normalizados para somarem `1.0`.

Entao, na pratica, o score hibrido fica:

```text
hybrid_score =
  0.6 * semantic_score +
  0.3 * keyword_score_normalized +
  0.1 * metadata_score
```

O que cada parcela significa:

- `semantic_score`
  - vem da busca vetorial
  - representa "parece semanticamente com o que estou procurando?"
- `keyword_score_normalized`
  - vem do matching lexical estilo BM25
  - representa "tem palavras muito parecidas ou iguais?"
- `metadata_score`
  - vem de sinais adicionais do chunk
  - representa "esse exemplo tem metadados que fazem sentido para este caso?"

Interpretacao pratica dos pesos:

- `60%` do peso esta na semelhanca semantica
- `30%` do peso esta na sobreposicao de palavras-chave
- `10%` do peso esta nos metadados

Em outras palavras:

- o BrinAI prioriza encontrar exemplos conceitualmente parecidos
- depois usa palavras-chave para ajustar melhor
- e usa metadados como um pequeno desempate inteligente

#### Como cada score e calculado

`semantic_score`:

- vem do `vector_store.search()`
- o codigo converte a distancia vetorial em score com `1 - distance`
- quanto mais perto de `1.0`, mais parecido semanticamente

`keyword_score_normalized`:

- parte do score BM25 calculado sobre `searchable_text`
- depois e normalizado dividindo pelo numero de keywords
- por fim e limitado a `1.0`

`metadata_score`:

- comeca com base `0.5`
- recebe `+0.3` se o `step_type` combinar
- recebe `+0.2` se o `interaction_type` combinar
- recebe `+0.1` se o chunk tiver `assertion_lib` conhecida
- no final e limitado a `1.0`

Exemplo simples:

- `semantic_score = 0.90`
- `keyword_score_normalized = 0.50`
- `metadata_score = 0.80`

Entao:

```text
hybrid_score =
  0.6 * 0.90 +
  0.3 * 0.50 +
  0.1 * 0.80

hybrid_score = 0.54 + 0.15 + 0.08 = 0.77
```

Esse `0.77` seria o score final do chunk nesse modo de retrieval.

#### Camada 2: reranking feature-aware usado hoje na geracao

No entanto, o caminho usado hoje pelo pipeline na geracao nao termina nessa formula `60/30/10`.

O metodo chamado e:

- `HybridBDDRetriever.retrieve_feature_aware()`

Nesse metodo, a logica ativa hoje faz:

1. busca varios chunks semanticamente parecidos
2. agrupa esses chunks por `feature_name`
3. calcula um score medio por feature
4. recalcula o score final de cada chunk com:

```text
combined_score =
  0.7 * step_score +
  0.3 * feature_score
```

Onde:

- `step_score` = quao parecido aquele chunk individual esta com a feature consultada
- `feature_score` = quao forte e, em media, aquela feature de origem como um todo

Interpretacao:

- `70%` favorece o step individual
- `30%` favorece a qualidade da feature de origem

Isso ajuda a evitar um problema comum:

- um step isolado pode parecer bom sozinho
- mas talvez venha de uma feature que, no conjunto, nao tem tanto a ver com a tarefa atual

Com esse reranking, o BrinAI tenta recuperar steps que sejam:

- bons individualmente
- e vindos de features globalmente parecidas

### 13.9.2 O que realmente esta ativo hoje

Para nao gerar confusao, vale separar bem:

- a classe `HybridBDDRetriever` tem uma formula hibrida geral `60/30/10`
- a geracao de steps no pipeline atual usa o caminho `feature-aware`, cujo score final observado hoje e `70/30`
- a correcao hoje usa `RAGRetriever` basico, ou seja, nao usa essa combinacao de pesos do retriever hibrido

Entao, quando alguem perguntar "quais pesos o RAG usa?", a resposta mais fiel ao codigo atual e:

- no retriever hibrido geral: `60% semantica`, `30% keywords`, `10% metadata`
- na geracao real via feature-aware reranking: `70% score do step`, `30% score da feature`
- na correcao: retrieval semantico simples

### 13.10 Como a busca funciona na correcao

Na correcao, o pipeline faz:

1. pega o `error_log`
2. pega o `current_code`
3. chama `RAGManager.get_context_for_correction()`

Aqui o manager usa o `RAGRetriever` basico, nao o feature-aware.

A query mistura:

- mensagem/log de erro
- trecho do codigo atual

Objetivo:

- trazer exemplos corretos que ajudem a consertar o padrao quebrado

### 13.11 Busca hibrida vs busca basica

Hoje, no codigo:

- geracao usa retrieval mais avancado, com feature-aware e dominio
- correcao usa retrieval basico por similaridade semantica

Isso e importante para documentacao porque mostra que o RAG nao e usado do mesmo jeito em todos os agentes.

### 13.12 Domain inference

O RAG classifica o dominio de uma feature ou step em:

- `ui`
- `api`
- `db`
- `cli`
- `general`

Essa inferencia vem de palavras-chave do proprio texto da feature e do codigo do step.

Isso ajuda a evitar exemplos de dominio errado.

Exemplo:

- uma feature de API deveria recuperar chunks de API, nao de UI

### 13.13 Como o contexto RAG entra no prompt

O `RAGContextBuilder` formata algo como:

- lista de exemplos similares
- repositorio de origem
- score de similaridade
- bloco de codigo do step recuperado

Esse texto entra diretamente no prompt como:

- `RAG reference examples (complete)` na geracao
- `Reference fixes` na correcao

### 13.14 O que o RAG nao faz hoje

Hoje o RAG:

- nao escreve no lugar do agente
- nao substitui a validacao local
- nao substitui o Docker
- nao entra diretamente no `PlanningAgent`
- nao persiste aprendizado de sucesso dentro do loop principal

Ele so recupera contexto externo util.

---

## 14. Estrategias de correcao e tomada de decisao

Quando a geracao falha, o `Pipeline` nao chama sempre o mesmo tipo de reparo.

Ele pode:

- pular patch incremental para erro de infraestrutura
- tentar `SEARCH/REPLACE`
- tentar `JSON diff`
- tentar `full regeneration`

Regras importantes:

- erro de infraestrutura pode levar a `retry_execution` sem mudar codigo
- se o modelo nao suporta JSON mode, o pipeline prefere `SEARCH/REPLACE`
- se o mesmo erro se repete, pode forcar regeneracao completa

Depois disso, o `patch_reranker` escolhe o melhor candidato.

---

## 15. O que cada agente entrega para o proximo

| Etapa | Entrada principal | Saida principal |
|---|---|---|
| `PlanningAgent` | snapshot bruto | `ExecutionPlan` |
| `UnifiedStepsAgent` | `ExecutionPlan` + RAG opcional | arquivo completo de steps |
| `pre_execution_gate` | arquivo gerado | decisao de bloquear ou liberar Docker |
| Docker | arquivo salvo + comandos | log real de execucao |
| `ErrorAnalysis` | log | categoria, hints, modulos proibidos |
| `CorrectionAgent` | plano + codigo + log + historico + RAG opcional | patches ou arquivo corrigido |
| `patch_reranker` | candidatos de correcao | melhor candidato |

---

## 16. Resumo final

Se for para guardar a ideia principal, e esta:

- o BrinAI nao e "um prompt so"
- ele e um loop com planejamento, geracao, avaliacao, correcao e memoria

Mais especificamente:

- `PlanningAgent` entende o problema e monta o plano
- `UnifiedStepsAgent` escreve o arquivo inicial
- `CorrectionAgent` repara de forma incremental ou regenerativa
- as tools reduzem ambiguidade e trazem sinais deterministas
- o `pre_execution_gate` evita desperdiçar Docker
- o Docker valida no ambiente real
- `ErrorHistory` faz o sistema lembrar do que ja falhou
- o RAG injeta exemplos reais para melhorar geracao e correcao

# BrinAI - AI Engineering Agent Architecture

> Referencia arquitetural inspirada na Figura 6-9 do livro *AI Engineering* (Chip Huyen), pagina 307 do PDF local [AI Engineering.pdf](</home/luciano/Documentos/Github/brin-ai/brin-ai/books/AI Engineering.pdf>), adaptada para a solucao completa do BrinAI.
>
> Atualizado em 2026-08-07. Para o snapshot operacional, consulte [PROJECT_STATUS.md](./PROJECT_STATUS.md).

---

## 1. Objetivo

O principio central que importamos do livro e:

- separar `planning`, `validation` e `execution`
- executar apenas planos e patches que passaram por validacao local
- reavaliar os resultados da execucao antes de decidir entre `finish`, `repair` ou `re-plan`

No BrinAI, isso nao aparece como um unico agente monolitico. A solucao completa e um *agent harness* com:

- agentes LLM especializados
- validadores deterministas
- runtime de execucao real em Docker
- memoria operacional de tentativas
- recuperacao de contexto via RAG
- telemetria, trajetorias e avaliacao offline

---

## 2. Mapeamento Livro -> BrinAI

| Conceito do livro | Papel no BrinAI |
|---|---|
| Query / Task | Snapshot + feature file + scenario alvo |
| Planner | `PlanningAgent` |
| Generated plan | `ExecutionPlan` |
| Evaluator | `Pipeline` + `pre_execution_gate` + `patch_reranker` + `ErrorAnalysis` |
| Executor | `UnifiedStepsAgent` e `CorrectionAgent` |
| Tools | Project tools, RAG, filesystem, build toolchain, Docker |
| Tool outputs | Logs Docker, saida Cucumber, patch summaries, tool traces, metricas |
| Finish | Testes aprovados + metricas/artefatos persistidos |

Observacao:
o livro tambem sugere classificador de intencao e geracao paralela de planos. No BrinAI, o equivalente atual e distribuido entre `ProjectInfo`, extracao de steps, `LanguageRouter` e heuristicas do `Pipeline`.

---

## 3. Diagrama 1 - Runtime Agentic Loop

```mermaid
flowchart LR
    A[Task Input<br/>snapshot + feature + scenario] --> B[Context and Intent Layer<br/>dataset loader<br/>ProjectInfo<br/>step extraction<br/>LanguageRouter]
    B --> C[Planner<br/>PlanningAgent]
    C --> D[(ExecutionPlan)]
    D --> E[Plan Evaluator<br/>schema checks<br/>dependency constraints<br/>tool insights]
    E -->|approved| F[Execution Orchestrator<br/>Pipeline]
    E -->|re-plan| C

    RAG[RAG Manager<br/>hybrid retrieval + context builder]
    RAG -. context .-> C
    RAG -. context .-> G
    RAG -. context .-> K

    F --> G[Primary Executor<br/>UnifiedStepsAgent]
    G --> H[(Candidate Code)]
    H --> I[Local Quality Gate<br/>syntax<br/>language guard<br/>step coverage<br/>compilation]

    I -->|pass| J[Runtime Executor<br/>write file<br/>permission fix<br/>Docker runner]
    I -->|fail| K[Repair Executor<br/>CorrectionAgent<br/>search/replace<br/>json diff<br/>full regeneration]

    TOOLS[Tool and Runtime Surface<br/>project tools<br/>filesystem<br/>build/test stack<br/>Docker]
    J --> TOOLS
    TOOLS --> L[(Execution Logs and Metrics)]
    L --> M[Outcome Evaluator<br/>ErrorAnalysis<br/>ErrorHistory<br/>patch reranker<br/>attempt policy]

    M -->|goal achieved| N[Finish]
    M -->|repair current code| K
    M -->|change strategy or re-plan| C
    K --> H
```

---

## 4. Diagrama 2 - Solucao Completa

```mermaid
flowchart TB
    subgraph InputPlane[Input Plane]
        I1[JSONL / JSON Dataset]
        I2[Repository Snapshot]
        I3[Feature File + Scenario]
    end

    subgraph ControlPlane[Agent Control Plane]
        C1[main.py]
        C2[Pipeline]
        C3[PlanningAgent]
        C4[UnifiedStepsAgent]
        C5[CorrectionAgent]
        C6[LanguageRouter]
    end

    subgraph ValidationPlane[Validation and Decision Plane]
        V1[ProjectInfo]
        V2[pre_execution_gate]
        V3[patch_reranker]
        V4[step_coverage]
        V5[syntax and compilation validators]
        V6[ErrorAnalysis + ErrorHistory]
    end

    subgraph KnowledgePlane[Knowledge and Retrieval Plane]
        K1[RAGManager]
        K2[HybridBDDRetriever]
        K3[Redis Vector Store]
        K4[RAG Dataset]
        K5[Context Builder]
    end

    subgraph ExecutionPlane[Execution Plane]
        X1[Workspace Files]
        X2[Permission Fix]
        X3[Docker Runner]
        X4[Cucumber / Build Toolchain]
    end

    subgraph ObservabilityPlane[Observability and Learning Plane]
        O1[logs/agent_*.txt]
        O2[TrajectorySaver]
        O3[attempts_log + patch metrics]
        O4[agent_results.json<br/>summary JSON<br/>metrics CSV<br/>tool traces]
        O5[Eval Runner<br/>Notebooks and Reports]
    end

    I1 --> C1
    I2 --> C2
    I3 --> C2

    C1 --> C2
    C2 --> C3
    C2 --> C6
    C6 --> C4
    C2 --> C5

    C2 --> V1
    C2 --> V2
    C2 --> V3
    V2 --> V4
    V2 --> V5
    C2 --> V6

    C2 --> K1
    K1 --> K2
    K2 --> K3
    K2 --> K4
    K1 --> K5
    K5 --> C3
    K5 --> C4
    K5 --> C5

    C4 --> X1
    C5 --> X1
    X1 --> X2
    X2 --> X3
    X3 --> X4
    X4 --> V6

    C2 --> O1
    C2 --> O2
    C2 --> O3
    C2 --> O4
    O2 --> O5
    O3 --> O5
    O4 --> O5

    V6 -. feedback .-> C2
    V3 -. selection feedback .-> C2
    O5 -. offline improvement .-> C2
```

---

## 5. Leitura Arquitetural

### 5.1 Online path

O caminho online da solucao e:

1. carregar o snapshot
2. gerar um `ExecutionPlan`
3. executar geracao inicial
4. validar localmente antes de gastar Docker
5. executar o ambiente real
6. avaliar o outcome real
7. decidir entre encerrar, corrigir ou replanejar

### 5.2 Decision layers

O BrinAI possui tres camadas distintas de decisao:

- `plan decision`: o que deve ser implementado e com qual estrategia
- `local quality decision`: se vale a pena executar o candidato
- `runtime outcome decision`: se o resultado realmente resolveu a task

Essa separacao e o ponto mais alinhado com o desenho do livro.

### 5.3 Memory and reflection

O BrinAI usa memoria operacional, nao memoria conversacional, para refletir melhor:

- `ErrorHistory` guarda falhas, estrategias e desfechos
- `ErrorAnalysis` transforma logs em sinais estruturados
- `patch_reranker` usa feedback local para escolher o melhor candidato
- `TrajectorySaver` preserva a execucao para analise posterior
- `cucumber_metrics_passed` trata summaries verdes de Cucumber como fonte funcional autoritativa

### 5.4 Knowledge augmentation

O RAG entra como contexto externo para os agentes e nao como substituto do loop agentico:

- ajuda `PlanningAgent` a escolher abordagens compativeis
- ajuda `UnifiedStepsAgent` a gerar codigo mais aderente
- ajuda `CorrectionAgent` a reparar com base em exemplos similares

---

## 6. Gaps para alinhamento ainda maior com o livro

Se quisermos aproximar ainda mais o BrinAI da referencia do livro, os proximos passos naturais sao:

1. adicionar geracao paralela de multiplos planos no `PlanningAgent`
2. explicitar um `PlanJudge` separado do `Pipeline`
3. manter uma camada formal de aprovacao humana para acoes de alto risco
4. armazenar feedback de execucao como memoria de longo prazo reutilizavel entre repositorios
5. separar ainda melhor metricas de `patch valido`, `gate local aprovado` e `teste aprovado`

---

## 7. Uso recomendado

Este documento deve ser usado como referencia principal quando o time precisar:

- apresentar a arquitetura do BrinAI
- evoluir o loop agentico
- discutir alinhamento com literatura de AI Engineering
- justificar novas camadas de validacao, memoria e avaliacao

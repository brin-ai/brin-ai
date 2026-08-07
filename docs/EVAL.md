# BrinAI — Sistema de Avaliação de Agentes

> Documentação completa do framework de avaliação (`src/eval/`), fundamentado em:  
> **Anthropic Engineering — "[Demystifying Evals for AI Agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)"** (2025)
>
> Estado atual em 2026-08-07: além do `eval_runner.py`, a CLI principal (`src/main.py`) também emite `*_metrics.csv` via `src/eval/baseline_metrics.py`, com colunas baseline-compatible e extras agenticos. Veja [PROJECT_STATUS.md](./PROJECT_STATUS.md).

---

## Sumário

1. [Por que avaliar agentes de IA?](#1-por-que-avaliar-agentes-de-ia)
2. [A estrutura de uma avaliação](#2-a-estrutura-de-uma-avaliação)
3. [Tipos de graders](#3-tipos-de-graders)
4. [Métricas: pass@k e pass^k](#4-métricas-passk-e-passk)
5. [Capability vs. Regression suites](#5-capability-vs-regression-suites)
6. [Como BrinAI se encaixa como coding agent](#6-como-brinai-se-encaixa-como-coding-agent)
7. [Arquitetura do sistema de avaliação](#7-arquitetura-do-sistema-de-avaliação)
8. [Referência das estruturas de dados](#8-referência-das-estruturas-de-dados)
9. [Os graders em detalhe](#9-os-graders-em-detalhe)
10. [EvalSuite — gerenciamento de tasks](#10-evalsuite--gerenciamento-de-tasks)
11. [EvaluationHarness — execução end-to-end](#11-evaluationharness--execução-end-to-end)
12. [Relatórios e output](#12-relatórios-e-output)
13. [CLI — eval_runner.py](#13-cli--eval_runnerpy)
14. [Guia de uso rápido](#14-guia-de-uso-rápido)
15. [Roadmap e boas práticas](#15-roadmap-e-boas-práticas)

---

## 1. Por que avaliar agentes de IA?

> *"Teams without evals get bogged down in reactive loops — fixing one failure, creating another, unable to distinguish real regressions from noise."*  
> — Anthropic Engineering, 2025

Sem avaliações formais, o desenvolvimento de agentes de IA fica preso num ciclo reativo:

```
Bug reportado em produção
        ↓
Reprodução manual (lenta)
        ↓
Correção ad-hoc
        ↓
Outra coisa regrediu
        ↓
Bug reportado em produção  (recomeça)
```

Para o BrinAI, essa situação é concreta: sem um harness de avaliação, a única forma de saber se uma mudança no `UnifiedStepsAgent` melhorou ou piorou a geração de step definitions era rodar o sistema manualmente sobre alguns snapshots e observar. Não havia como:

- Distinguir regressões reais de ruído estocástico do LLM
- Medir o impacto de uma troca de modelo ou ajuste de prompt
- Quantificar a melhora ao adicionar exemplos ao `CorrectionAgent`
- Garantir que Node.js funcionando não regrediu ao melhorar Java

O sistema de avaliação implementado aqui resolve esses problemas com medição sistemática e reproduzível.

---

## 2. A estrutura de uma avaliação

A literatura (Anthropic, 2025) define a terminologia padrão para avaliações de agentes. Cada conceito tem um análogo direto no BrinAI:

| Termo da literatura | Definição | Equivalente em BrinAI |
|---|---|---|
| **Task** (problema) | Caso de teste com inputs e critérios de sucesso | Um snapshot JSONL (feature Gherkin + código de contexto + comandos Docker) |
| **Trial** | Uma execução do agente sobre uma task | Uma chamada a `Pipeline.run(snapshot)` |
| **Transcript** | Registro completo de uma trial | `attempts_log` + `final_code` + `cucumber_metrics` + logs Docker + tool traces |
| **Outcome** | Estado final do ambiente após a trial | Passou/falhou no Docker + métricas Cucumber reais |
| **Grader** | Lógica de pontuação de um aspecto | `CucumberGrader`, `StepCoverageGrader`, `EfficiencyGrader`, `CodeQualityGrader` |
| **Evaluation harness** | Infraestrutura que roda evals end-to-end | `EvaluationHarness` em `src/eval/harness.py` |
| **Agent harness** | Sistema que permite ao modelo agir como agente | `Pipeline` em `src/core/pipeline.py` |
| **Evaluation suite** | Coleção de tasks com objetivo comum | `EvalSuite` em `src/eval/suite.py` |

### Fluxo baseline-compatible atual

A execução operacional por `src/main.py` calcula, para cada resultado, uma linha com `src/eval/baseline_metrics.compute_row()`. Esse CSV preserva as colunas do baseline do `gwt-llms-research` e acrescenta campos do BrinAI agentico: `attempts`, `winning_agent`, `winning_strategy`, `rag_enabled`, `rag_mode`, custos por agente e tool traces. A classificação funcional prioriza métricas Cucumber verdes; se scenarios/steps passaram no runtime, o resultado não é rebaixado por proxies estáticos defasados de cobertura.

### Diagrama: Estrutura de uma Avaliação BrinAI

```
╔══════════════════════════════════════════════════════════════════╗
║                       EVAL SUITE                                 ║
║  (coleção de tasks com objetivo compartilhado)                   ║
║                                                                  ║
║  ┌──────────────────────────────────────────────────────────┐    ║
║  │  TASK: "vinjatovix_ts-api::Register with valid creds"    │    ║
║  │                                                          │    ║
║  │  TRIAL 1          TRIAL 2          TRIAL 3               │    ║
║  │  ┌─────────┐      ┌─────────┐      ┌─────────┐           │    ║
║  │  │Pipeline │      │Pipeline │      │Pipeline │           │    ║
║  │  │  .run() │      │  .run() │      │  .run() │           │    ║
║  │  └────┬────┘      └────┬────┘      └────┬────┘           │    ║
║  │       │                │                │                │    ║
║  │  TRANSCRIPT 1     TRANSCRIPT 2     TRANSCRIPT 3          │    ║ 
║  │  (attempts_log    (attempts_log    (attempts_log         │    ║
║  │   final_code       final_code       final_code           │    ║
║  │   docker_logs)     docker_logs)     docker_logs)         │    ║
║  │       │                │                │                │    ║
║  │  ┌────▼────────────────▼────────────────▼────────┐       │    ║
║  │  │              GRADERS                          │       │    ║
║  │  │  CucumberGrader · StepCoverageGrader          │       │    ║
║  │  │  EfficiencyGrader · CodeQualityGrader         │       │    ║
║  │  └────────────────────┬───────────────────────────┘      │    ║
║  │                       │                                  │    ║
║  │              TASK RESULT                                 │    ║
║  │  pass@1=67%  pass@2=89%  pass@3=100%                     │    ║
║  │  pass^1=67%  pass^2=44%  pass^3=30%                      │    ║
║  └──────────────────────────────────────────────────────────┘    ║
╚══════════════════════════════════════════════════════════════════╝
```

> **Referência original (Anthropic):**
> ![Estrutura de avaliação de agentes](https://www-cdn.anthropic.com/images/4zrzovbb/website/0205b36f9639fc27f2f6566f73cb56b06f59d555-4584x2580.png)
> *Fonte: Anthropic Engineering, "Demystifying Evals for AI Agents", 2025*

### Por que múltiplas trials?

Modelos LLM são não-determinísticos: a mesma task pode passar em uma execução e falhar em outra. Uma única trial não é suficiente para medir a performance real do agente. Múltiplas trials permitem calcular estimadores estatísticos robustos (pass@k, pass^k) e distinguir falhas sistemáticas de ruído.

---

## 3. Tipos de graders

O artigo da Anthropic categoriza graders em três tipos. O BrinAI implementa dois deles (code e model), com suporte estrutural para human:

### 3.1 Code-based graders (determinísticos)

> *"Fast, cheap, objective, reproducible, easy to debug."*

| Grader BrinAI | O que verifica | Tipo de check |
|---|---|---|
| `CucumberGrader` | Testes Cucumber passaram no Docker? | Outcome verification |
| `StepCoverageGrader` | Todos os steps Gherkin têm implementação? | Static analysis |
| `EfficiencyGrader` | Quantas tentativas? Quanto tempo? Houve ciclos? | Transcript analysis |

**Vantagens para BrinAI:** Software é diretamente verificável — ou o Docker retorna sucesso com todos os cenários passando, ou não. O `CucumberGrader` é o grader mais importante e mais confiável do sistema.

**Limitações:** O `StepCoverageGrader` é estático — não executa o código, apenas analisa se os padrões de step estão presentes. Um agente poderia passar na cobertura estática com steps sintaticamente presentes mas semanticamente incorretos.

### 3.2 Model-based graders (LLM-as-judge)

> *"Flexible, scalable, captures nuance, handles open-ended tasks."*

| Grader BrinAI | Dimensões avaliadas | Modelo |
|---|---|---|
| `CodeQualityGrader` | Completeness, correctness, idiomatic style, parameter handling, robustness | LLM configurado por `--eval-model` ou mesmo modelo da trial |

**Rubrica estruturada (5 dimensões):**

```
┌──────────────────────────────────────────────────────────────────┐
│  RUBRICA DE QUALIDADE DE CÓDIGO (CodeQualityGrader)              │
├─────────────────────────┬────────┬───────────────────────────────┤
│ Dimensão                │ Peso   │ O que mede                    │
├─────────────────────────┼────────┼───────────────────────────────┤
│ step_completeness       │  30%   │ Todos os steps implementados? │
│ code_correctness        │  30%   │ Código correto sintática e    │
│                         │        │ semanticamente?               │
│ idiomatic_style         │  15%   │ Convenções da linguagem/      │
│                         │        │ framework Cucumber?           │
│ parameter_handling      │  15%   │ Parâmetros capturados e       │
│                         │        │ usados corretamente?          │
│ robustness              │  10%   │ Sem hardcodes frágeis,        │
│                         │        │ sem anti-padrões?             │
└─────────────────────────┴────────┴───────────────────────────────┘
```

**Por que usar um modelo como juiz?** Segundo a Anthropic, graders LLM são valiosos para capturar nuances que checagens determinísticas não capturam — como estilo de código idiomático ou qualidade de tratamento de parâmetros. No BrinAI, o juiz pode ser o mesmo modelo da trial ou um modelo dedicado via `--eval-model`; em ambos os casos deve ser **calibrado periodicamente com avaliação humana**.

> ⚠️ *"LLM-as-judge graders should be closely calibrated with human experts to gain confidence that there is little divergence between the human grading and model grading."* — Anthropic Engineering

### 3.3 Comparativo entre tipos de grader

```
               Velocidade   Custo    Objetividade   Nuance
               ─────────────────────────────────────────────
code-based        ████████    ████████    ████████      ████
model-based       █████       █████       █████         ████████
human             ██          ██          ████████████  ████████████

BrinAI usa:  code (primário) + model (qualidade) — sem human por ora
```

---

## 4. Métricas: pass@k e pass^k

Duas métricas da literatura são implementadas em `src/eval/metrics.py`:

### 4.1 pass@k — "Ao menos uma de k trials passa"

> *"pass@k measures the likelihood that an agent gets at least one correct solution in k attempts."*

**Referência:** Chen et al., NeurIPS 2021 — *"Evaluating Large Language Models Trained on Code"*

**Fórmula (estimador não-viesado):**

$$\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$$

Onde:
- `n` = total de trials executadas  
- `c` = número de trials bem-sucedidas
- `k` = número de trials amostradas (k ≤ n)

**Implementação:**
```python
from math import comb

def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)
```

**Exemplo prático BrinAI:**  
5 trials executadas sobre a task "Register with valid credentials", 3 passaram:

```
pass@1 = 60.0%   (1 tentativa — acerta na primeira vez?)
pass@2 = 90.0%   (2 tentativas — encontra solução em 2?)
pass@3 = 100.0%  (3 tentativas — qualquer uma das 3 resolve?)
```

**Quando usar para BrinAI:** pass@1 é o mais relevante em produção — o sistema roda com `max_attempts=4` internamente, então o que o usuário espera é que a primeira execução (`trial=1`) entregue code funcional. Pass@k maiores ajudam a entender se o problema é de capacidade ou de consistência.

### 4.2 pass^k — "Todas as k trials passam"

> *"pass^k measures the probability that all k trials succeed. This metric especially matters for customer-facing agents where users expect reliable behavior every time."*

**Referência:** Yao et al., 2024 — *"τ-Bench: A Benchmark for Tool-Agent-User Interaction"*

**Fórmula:**

$$\text{pass}^k = \left(\frac{c}{n}\right)^k$$

**Implementação:**
```python
def pass_k_all(n: int, c: int, k: int) -> float:
    if n == 0:
        return 0.0
    p = c / n
    return p ** k
```

**Exemplo prático BrinAI:**  
Mesmos 5 trials, 3 sucessos:

```
pass^1 = 60.0%   (qualquer trial passa? — 60%)
pass^2 = 36.0%   (2 trials consecutivas passam? — 36%)
pass^3 = 21.6%   (3 trials todas passam? — 21.6%)
```

**Quando usar para BrinAI:** pass^k mede **consistência** — crucial se o BrinAI for integrado em CI/CD de times de desenvolvimento onde falhas intermitentes são inaceitáveis.

### 4.3 Divergência entre pass@k e pass^k

> ![Divergência de métricas](https://www-cdn.anthropic.com/images/4zrzovbb/website/3ddac5be07a0773922ec9df06afec55922f8194a-4584x2580.png)  
> *"pass@k and pass^k diverge as trials increase. At k=1, they're identical. By k=10, they tell opposite stories."* — Anthropic Engineering

```
k=1:   pass@1 = pass^1 = success_rate         (idênticos)
k→∞:   pass@k → 100%                          (qualquer sucesso satisfaz)
k→∞:   pass^k → 0%                            (consistência total impossível)
```

Para BrinAI, uma tarefa com `pass@3 = 100%` mas `pass^3 = 22%` sinaliza que o agente **consegue** resolver o problema, mas de forma **inconsistente** — sugere investigar o nível de temperatura do modelo ou aumentar o `max_attempts`.

---

## 5. Capability vs. Regression suites

> *"Capability evals ask 'What can this agent do well?' They should start at a low pass rate. Regression evals ask 'Does the agent still handle all the tasks it used to?' and should have a nearly 100% pass rate."*

O `EvalSuite` suporta ambos os tipos:

### 5.1 Capability Suite

- **Propósito:** Medir o que o agente consegue fazer — uma "colina a escalar"
- **Pass rate esperado:** Baixo no início (20–60%), sobe conforme o agente melhora
- **Uso no BrinAI:** Testar geração de step definitions em repositórios novos (ex.: novos frameworks como Playwright, Cypress, Selenium)
- **Alerta de saturação:** Quando `pass@1 ≥ 95%`, a suite está saturada — não gera mais sinal de melhoria

```
Ciclo de vida de uma Capability Suite:

   Início          Iteração           Saturação (≥ 95%)
   pass@1 ≈ 30%   pass@1 ≈ 60%       pass@1 ≈ 97%
      ↓                ↓                  ↓
   Investiga        Melhora            Gradua para
   falhas          prompts/modelo      Regression Suite
```

### 5.2 Regression Suite

- **Propósito:** Garantir que nada regrediu — "não quebra o que funcionava"
- **Pass rate esperado:** ≥ 95% sempre
- **Uso no BrinAI:** Conjunto de snapshots que o sistema já resolvia bem; executado a cada mudança no modelo ou nos agentes
- **Alerta de regressão:** Se `pass@1 < 80%`, o CLI retorna `exit code 1` (falha CI/CD)

### 5.3 "Graduação" de suites

```
Capability Suite → pass@1 atinge 95% → Gradua para Regression Suite
                                                ↓
                   Nova Capability Suite com tasks mais difíceis
```

**Em código:**
```python
# Dividir um dataset em capability (80%) e regression (20%)
cap_suite, reg_suite = EvalSuite.split_capability_regression(
    tasks        = all_tasks,
    reg_fraction = 0.2,
    seed         = 42,      # reprodutibilidade
)
```

---

## 6. Como BrinAI se encaixa como coding agent

> *"Coding agents write, test, and debug code, navigating codebases and running commands much like a human developer. Effective evals for modern coding agents usually rely on well-specified tasks, stable test environments, and thorough tests for the generated code."*

O BrinAI é um **coding agent especializado em BDD** com as seguintes características:

### 6.1 Analogia com benchmarks da literatura

| Benchmark | O que faz | Analogia BrinAI |
|---|---|---|
| [SWE-bench Verified](https://www.swebench.com/) | GitHub issues → PRs que passam nos testes | Snapshot JSONL → step definitions que passam no Docker |
| [Terminal-Bench](https://www.tbench.ai/) | Tarefas técnicas end-to-end | Geração de código + execução real de testes |

**Diferença principal:** O BrinAI não modifica código existente (como SWE-bench), mas **gera código novo** a partir de especificações Gherkin. O grader determinístico é idêntico em ambos: *os testes passam?*

### 6.2 Diagrama do fluxo de avaliação BrinAI

```
SNAPSHOT (task)                    GRADERS (outcome + transcript)
┌──────────────────────┐            ┌─────────────────────────────┐
│ feature_content      │            │ CucumberGrader              │
│  Feature: Login      │            │  ├─ execution_passed (40%)  │
│    Given user "X"    │            │  ├─ scenarios_passed (35%)  │
│    When enters pwd   │   Trial    │  └─ steps_passed (25%)      │
│    Then redirected   │ ─────────→ │                             │
│                      │            │ StepCoverageGrader          │
│ system_code_files    │            │  └─ cobertura estática      │
│  (User.ts, api.ts)   │            │     todos os steps def.?    │
│                      │            │                             │
│ commands             │            │ EfficiencyGrader            │
│  ["docker-compose    │            │  ├─ tentativas (50%)        │
│   -f test.yml up"]   │            │  ├─ tempo (30%)             │
│                      │            │  └─ progressão erros (20%)  │
│ snapshot_path        │            │                             │
│ language: nodejs     │            │ CodeQualityGrader [LLM]     │
└──────────────────────┘            │  ├─ step_completeness (30%) │
                                    │  ├─ code_correctness (30%)  │
PIPELINE (agent harness)            │  ├─ idiomatic_style (15%)   │
┌──────────────────────┐            │  ├─ parameter_handling (15%)│
│ PlanningAgent        │            │  └─ robustness (10%)        │
│   → ExecutionPlan    │            └─────────────────────────────┘
│ UnifiedStepsAgent    │                          │
│   → step_definitions │                          ▼
│ Docker exec          │            TASK RESULT
│ CorrectionAgent      │            ┌────────────────┐
│   → fixed code       │            │ pass@k, pass^k │
│ Docker exec (retry)  │            │ grader_scores  │
└──────────────────────┘            └────────────────┘
```

### 6.3 O que "outcome" significa para BrinAI

> *"The outcome is the final state in the environment at the end of the trial."*

Para o BrinAI, o **outcome** não é o que o agente *disse* que fez (o texto da resposta LLM), mas o que *aconteceu de fato* no ambiente Docker:

```
Outcome ≠ "O agente gerou código de step definitions"
Outcome = "O Docker executou e os testes Cucumber passaram"
```

Isso é análogo ao exemplo da reserva de voo do artigo: a afirmação "Your flight has been booked" não é o outcome — a existência da reserva no banco de dados SQL é o outcome. Para o BrinAI, o código gerado não é o outcome — os **cenários Cucumber passando no container Docker** é o outcome.

---

## 7. Arquitetura do sistema de avaliação

### 7.1 Estrutura de arquivos

```
src/
├── eval_runner.py          ← CLI de entrada
└── eval/
    ├── __init__.py         ← API pública do pacote
    ├── task.py             ← Estruturas de dados (EvalTask, Trial, Transcript...)
    ├── metrics.py          ← pass@k, pass^k, métricas agregadas
    ├── suite.py            ← EvalSuite (coleção de tasks)
    ├── harness.py          ← EvaluationHarness + SuiteResult
    ├── reporter.py         ← Rich console + JSON export
    └── graders/
        ├── __init__.py
        ├── base.py         ← BaseGrader (ABC)
        ├── cucumber.py     ← CucumberGrader [code]
        ├── coverage.py     ← StepCoverageGrader [code]
        ├── efficiency.py   ← EfficiencyGrader [code]
        └── quality.py      ← CodeQualityGrader [model]
```

### 7.2 Fluxo de execução do harness

```
EvalSuite.from_jsonl("data/sample.jsonl")
        │
        ▼
EvaluationHarness.run_suite(suite, n_trials=3)
        │
        ├─ Para cada EvalTask:
        │   │
        │   └─ Para cada trial (1..n_trials):
        │       │
        │       ├─ Pipeline.run(snapshot)
        │       │   ├─ PlanningAgent.plan()
        │       │   ├─ UnifiedStepsAgent.generate()
        │       │   ├─ Docker exec
        │       │   └─ CorrectionAgent (se falhou) + retry
        │       │
        │       ├─ Transcript criado com pipeline_result
        │       │
        │       └─ Graders aplicados:
        │           ├─ CucumberGrader.grade(trial)
        │           ├─ StepCoverageGrader.grade(trial)
        │           ├─ EfficiencyGrader.grade(trial)
        │           └─ CodeQualityGrader.grade(trial)
        │
        ├─ compute_task_metrics(task_result)
        │   ├─ pass@1, pass@2, ... pass@k
        │   └─ pass^1, pass^2, ... pass^k
        │
        └─ aggregate_suite_metrics(all_task_results)

SuiteResult → EvalReporter.print_report() + save_json()
```

---

## 8. Referência das estruturas de dados

### 8.1 `EvalTask`

Um caso de teste com inputs e critérios de sucesso. Deve ser **não ambíguo**: dois especialistas devem chegar ao mesmo veredito (passou/falhou) de forma independente.

```python
@dataclass
class EvalTask:
    id:         str           # "vinjatovix_ts-api::Register with valid credentials"
    snapshot:   Dict          # Snapshot JSONL completo (entrada para Pipeline.run())
    suite_type: str           # "capability" | "regression"
    tags:       List[str]     # ["nodejs"], ["java"], ["ruby"]

    # Propriedades derivadas do snapshot:
    language:      str        # snapshot["language"]
    repository:    str        # snapshot["repository"]
    scenario_name: str        # snapshot["scenario_name"]
    feature_content: str      # snapshot["feature_content"] — Gherkin completo
```

**Boas práticas para definição de tasks:**

> *"Each task should be passable by an agent that follows instructions correctly. A 0% pass rate across many trials (pass@100 = 0%) is most often a signal of a broken task, not an incapable agent."*

Para verificar se uma task está bem definida:
1. Um humano consegue escrever o step definition manualmente?
2. O grader Cucumber passa quando o código correto é fornecido?
3. Há ambiguidade na especificação Gherkin que poderia causar falha legítima?

### 8.2 `Trial`

Uma tentativa do agente sobre uma task. Contém o transcript completo e os resultados dos graders.

```python
@dataclass
class Trial:
    task_id:        str
    trial_num:      int                     # 1-indexed
    transcript:     Transcript
    grader_results: Dict[str, GraderResult] # grader_name → resultado
    started_at:     str
    finished_at:    Optional[str]

    # Propriedades:
    passed:          bool   # True se Cucumber passou (grader primário)
    composite_score: float  # Média dos scores de todos os graders
```

### 8.3 `Transcript`

O registro completo de uma trial — análogo ao "full messages array" da API Anthropic.

```python
@dataclass
class Transcript:
    pipeline_result: Dict    # Saída bruta de Pipeline.run()

    # Propriedades derivadas:
    success:         bool         # pipeline_result["success"]
    attempts:        int          # Tentativas internas do pipeline (1–max_attempts)
    elapsed_s:       float        # Soma de elapsed_s de cada tentativa
    final_code:      Optional[str]  # Código final gerado
    cucumber_metrics: Dict        # Métricas Cucumber do Docker
    attempts_log:    List[Dict]   # Log detalhado de cada tentativa
```

**Estrutura do `attempts_log` (exemplo):**

```json
[
  {
    "attempt": 1,
    "phase": "geração",
    "passed": false,
    "elapsed_s": 45,
    "cucumber_metrics": {"scenarios": {"failed": 1, "total": 1}, "steps": {}},
    "error_analysis": {
      "primary_category": "missing_module",
      "missing_modules": ["@playwright/test"],
      "hints": ["Instale o módulo via npm install @playwright/test"]
    },
    "log_tail": "Error: Cannot find module '@playwright/test'..."
  },
  {
    "attempt": 2,
    "phase": "correção",
    "passed": true,
    "elapsed_s": 38,
    "cucumber_metrics": {"scenarios": {"passed": 1, "total": 1}, "steps": {"passed": 3, "total": 3}},
    "error_analysis": null
  }
]
```

### 8.4 `GraderResult`

```python
@dataclass
class GraderResult:
    grader_name:  str          # "cucumber", "step_coverage", "efficiency", "code_quality"
    score:        float        # 0.0 – 1.0
    passed:       bool         # score >= pass_threshold do grader
    assertions:   List[Assertion]
    details:      Dict         # Métricas detalhadas
    grader_type:  str          # "code" | "model" | "human"
    error:        Optional[str]  # Se o grader falhou internamente

@dataclass
class Assertion:
    name:   str    # "execution_passed", "scenarios_passed", etc.
    passed: bool
    score:  float  # 0.0 – 1.0
    detail: str    # Explicação legível por humano
```

### 8.5 `TaskResult`

```python
@dataclass
class TaskResult:
    task:          EvalTask
    trials:        List[Trial]
    pass_at:       Dict[int, float]   # {1: 0.6, 2: 0.9, 3: 1.0}
    pass_k_all:    Dict[int, float]   # {1: 0.6, 2: 0.36, 3: 0.216}
    grader_scores: Dict[str, float]   # {"cucumber": 0.95, "efficiency": 0.82, ...}

    # Propriedades:
    n_trials:    int
    n_successes: int
    success_rate: float
    avg_attempts: float    # Média de tentativas nas trials
    avg_elapsed_s: float   # Tempo médio por trial
```

---

## 9. Os graders em detalhe

### 9.1 CucumberGrader — grader primário

**Arquivo:** `src/eval/graders/cucumber.py`  
**Tipo:** `code` (determinístico)  
**Pass threshold:** 50%

Este é o grader mais importante: verifica o **outcome real** do agente — se os testes Cucumber executaram com sucesso no container Docker.

#### Scoring

```
Score final = 40% × execution + 35% × scenarios + 25% × steps
```

| Assertion | O que verifica | Score |
|---|---|---|
| `execution_passed` | Docker/Cucumber retornou sucesso | 0.0 ou 1.0 |
| `scenarios_passed` | Cenários passados / total de cenários | sc_passed / sc_total |
| `steps_passed` | Steps passados / total de steps | st_passed / st_total |

**Por que três dimensões?** Para implementar **crédito parcial**:

> *"A support agent that correctly identifies the problem and verifies the customer but fails to process a refund is meaningfully better than one that fails immediately. It's important to represent this continuum of success in results."* — Anthropic Engineering

Para o BrinAI, um agente que gera step definitions que passam 2 de 3 cenários é **melhor** que um que falha em todos. O CucumberGrader representa esse continuum.

#### Exemplo de saída

```
CucumberGrader: score=0.85  passed=True  type=code
  [✅] execution_passed: Docker/Cucumber retornou sucesso
  [✅] scenarios_passed: 2/3 cenários passaram
  [❌] steps_passed: 5/7 steps passaram | 2 undefined
```

### 9.2 StepCoverageGrader — análise estática

**Arquivo:** `src/eval/graders/coverage.py`  
**Tipo:** `code` (análise estática)  
**Pass threshold:** 80% de cobertura

Verifica **estaticamente** (sem executar) se todos os steps do arquivo Gherkin possuem uma step definition correspondente no código gerado.

#### Matching de steps

O matching é **language-aware** e usa três estratégias em cascata:

```
Estratégia 1: Pattern → Regex → match com step Gherkin
  Ex: "the user {string} is on the login page"
      → regex: the user ["\'][^"\']*["\'] is on the login page
      → match: 'the user "john" is on the login page' ✅

Estratégia 2: Regex literal do step definition → match com step
  Ex: /^the user (.+) logs in$/
      → re.search() contra o step Gherkin ✅

Estratégia 3: Normalização textual (fallback)
  Ex: Remove parâmetros e compara substring
      "they should be redirected" ⊂ "they should be redirected to the dashboard" ✅
```

**Linguagens suportadas:**

| Linguagem | Padrão de extração |
|---|---|
| Node.js / TypeScript | `Given('pattern', ...)` ou `Given(/regex/, ...)` |
| Java | `@Given("pattern")` (annotation-based) |
| Ruby | `Given('pattern') { }` ou `Given(/regex/) { }` |

#### Exemplo de saída

```
StepCoverageGrader: score=0.67  passed=False  type=code
  [✅] step:the user "john" is on the login page: → 'the user {string} is on the login page'
  [✅] step:they enter password "secret": → 'they enter password {string}'
  [❌] step:they should see error "Invalid credentials": Sem step definition correspondente
```

### 9.3 EfficiencyGrader — análise de transcript

**Arquivo:** `src/eval/graders/efficiency.py`  
**Tipo:** `code` (transcript analysis)  
**Pass threshold:** 40% (limiar baixo — eficiência é bônus, não requisito)

> *"tracked_metrics: n_turns, n_toolcalls, n_total_tokens, latency"* — Anthropic Engineering

Mede o *como* o agente chegou ao resultado, não o *o que* entregou (papel do CucumberGrader).

#### Dimensões

```
Score final = 50% × attempt_efficiency + 30% × time_efficiency + 20% × error_progression
```

**1. Attempt Efficiency (50%)**

```
score = (max_attempts + 1 - attempts) / max_attempts

  1 tentativa  → score = 1.00  (100% eficiente — pass@1 interno)
  2 tentativas → score = 0.75  (1 correção)
  3 tentativas → score = 0.50  (2 correções)
  4 tentativas → score = 0.25  (chegou no limite)
```

**2. Time Efficiency (30%)**

```
benchmark = 120s (tarefa concluída em até 2 min = máxima eficiência)

  elapsed ≤ 120s  → score ∈ [0.6, 1.0]  (decai linearmente)
  elapsed > 120s  → score ∈ [0.0, 0.6]  (decai até 0 em 2× benchmark = 240s)
```

**3. Error Progression (20%)**

Verifica se o agente **progrediu** na resolução de erros (categorias de erro distintas) ou ficou em ciclo (mesmo erro repetido):

```
Progressão boa:   missing_module → syntax_error → type_error  → passou   ✅
Ciclo detectado:  syntax_error   → syntax_error → syntax_error → passou  ⚠️
```

```
score = (n_categorias_únicas / n_total_falhas) × (1 - penalidade_ciclo)
```

### 9.4 CodeQualityGrader — LLM-as-judge

**Arquivo:** `src/eval/graders/quality.py`  
**Tipo:** `model` (LLM com rubrica estruturada)  
**Pass threshold:** 60%

> *"Grade each dimension with an isolated LLM-as-judge rather than using one to grade all dimensions."*

O grader usa o LLM configurado no runner para avaliar o código gerado contra uma rubrica de 5 dimensões, retornando JSON estruturado. O default é reaproveitar o mesmo modelo da trial; `--eval-model` permite escolher outro provider/modelo.

#### Prompt da rubrica

```
Dimensões avaliadas (0–10 por dimensão):

1. step_completeness  (peso 30%) — Todos os steps do Gherkin implementados?
2. code_correctness   (peso 30%) — Código sintáticamente e semanticamente correto?
3. idiomatic_style    (peso 15%) — Segue convenções da linguagem e do Cucumber?
4. parameter_handling (peso 15%) — Parâmetros capturados e usados corretamente?
5. robustness         (peso 10%) — Sem hardcodes frágeis, sem anti-padrões?
```

#### Tratamento de incerteza

O LLM pode retornar `null` para qualquer dimensão quando não tem informação suficiente. O grader exclui essas dimensões do cálculo de score (ao invés de tratar como 0):

```json
{
  "step_completeness": {"score": 8, "justification": "3 de 3 steps implementados"},
  "code_correctness":  {"score": 9, "justification": "Sintaxe correta para TypeScript"},
  "idiomatic_style":   {"score": null, "justification": "Sem contexto suficiente"},
  "parameter_handling": {"score": 7, "justification": "Parâmetros capturados corretamente"},
  "robustness":        {"score": 6, "justification": "Sem hardcodes óbvios"}
}
```

> ⚠️ **Importante:** A Anthropic recomenda calibrar graders LLM periodicamente com avaliação humana. O `CodeQualityGrader` deve ser revisado quando o modelo base mudar.

---

## 10. EvalSuite — gerenciamento de tasks

**Arquivo:** `src/eval/suite.py`

### Carregamento de dados

```python
from src.eval.suite import EvalSuite

# Carrega o dataset completo
suite = EvalSuite.from_jsonl("data/GivenWhenThenVerified.jsonl")

# Com filtros
suite_nodejs = EvalSuite.from_jsonl(
    "data/GivenWhenThenVerified.jsonl",
    suite_name       = "nodejs-capability",
    suite_type       = "capability",
    filter_language  = "nodejs",
    max_tasks        = 50,
)

# Suíte de regressão com apenas repositórios conhecidos
suite_reg = EvalSuite.from_jsonl(
    "data/sample.jsonl",
    suite_type = "regression",
)
```

### Filtragem e composição

```python
# Por linguagem
nodejs_suite = suite.filter_by_language("nodejs")
java_suite   = suite.filter_by_language("java")

# Por repositório
repo_suite = suite.filter_by_repository("suffolklitlab")

# Amostra aleatória reproduzível
sample_suite = suite.sample(n=30, seed=42)

# Split capability/regression
cap_suite, reg_suite = EvalSuite.split_capability_regression(
    suite.tasks,
    reg_fraction = 0.2,   # 20% para regression
    seed         = 42,
)
```

### Composição do dataset BrinAI

O arquivo `data/GivenWhenThenVerified.jsonl` contém **794 snapshots** de repositórios reais do GitHub, distribuídos entre Node.js, Java e Ruby. Para começar:

> *"20-50 simple tasks drawn from real failures is a great start."* — Anthropic Engineering

```python
# Recomendação: começar pequeno
starter_suite = EvalSuite.from_jsonl("data/sample.jsonl")  # 3 tasks

# Escalar quando o sistema estiver funcionando bem
full_suite = EvalSuite.from_jsonl(
    "data/GivenWhenThenVerified.jsonl",
    max_tasks = 50,
)
```

---

## 11. EvaluationHarness — execução end-to-end

**Arquivo:** `src/eval/harness.py`

> *"An evaluation harness is the infrastructure that runs evals end-to-end. It provides instructions and tools, runs tasks concurrently, records all the steps, grades outputs, and aggregates results."*

### Instanciação

```python
from src.eval.harness import EvaluationHarness
from src.eval.graders.cucumber import CucumberGrader
from src.eval.graders.coverage import StepCoverageGrader
from src.eval.graders.efficiency import EfficiencyGrader
from src.eval.graders.quality import CodeQualityGrader

harness = EvaluationHarness(
    pipeline    = pipeline,          # Pipeline BrinAI
    graders     = [
        CucumberGrader(),            # Grader primário (obrigatório)
        StepCoverageGrader(),        # Análise estática
        EfficiencyGrader(max_attempts=4, time_benchmark=120),
        CodeQualityGrader(llm=llm),  # Opcional — usa o LLM configurado
    ],
    max_workers = 1,    # 1 = sequencial (recomendado com Docker compartilhado)
    max_k       = 5,    # Calcula pass@1..5 e pass^1..5
    verbose     = True,
)
```

### Execução

```python
# Suite completa
result = harness.run_suite(suite, n_trials=3)

# Task individual
task_result = harness.run_task(task, n_trials=5)
```

### Isolamento entre trials

> *"Each trial should be 'isolated' by starting from a clean environment. Unnecessary shared state between runs can cause correlated failures due to infrastructure flakiness rather than agent performance."*

O BrinAI já implementa isolamento naturalmente:
- Cada `Pipeline.run()` recria os arquivos no `snapshot_path`
- Cada execução Docker começa de um estado limpo
- O `ErrorHistory` é resetado a cada trial (novo `local_history`)

**⚠️ Cuidado com Docker shared state:** Se rodar com `max_workers > 1`, múltiplas trials podem compartilhar recursos Docker (imagens cached, volumes). Recomenda-se `max_workers=1` para garantir isolamento total.

---

## 12. Relatórios e output

**Arquivo:** `src/eval/reporter.py`

### Console (Rich)

O relatório no console usa Rich para formatação rica com tabelas, barras de progresso e alertas coloridos:

```
╭─────────────────────────────────────────────────────────╮
│ BrinAI Evaluation Report                                │
│ Suite: 'nodejs-capability'  🔬 [capability]             │
│ Iniciado: 2026-03-10T00:33:36  Finalizado: ...          │
╰─────────────────────────────────────────────────────────╯

📊 Métricas Globais
  Tasks:          50
  Trials totais:  150  (3 por task)
  Success rate:   68.0%  [██████░░░░]

  pass@k (ao menos 1 em k trials — Chen et al., 2021):
    k=1: 68.0%  [██████░░░░]
    k=2: 89.8%  [████████░░]
    k=3: 96.5%  [█████████░]

  pass^k (todas as k trials — τ-Bench, Yao et al., 2024):
    k=1: 68.0%  [██████░░░░]
    k=2: 46.2%  [████░░░░░░]
    k=3: 31.5%  [███░░░░░░░]

🌐 Por Linguagem
  nodejs      32/42  (76.2%)  [███████░░░]
  java         2/5   (40.0%)  [████░░░░░░]
  ruby         0/3   (0.0%)   [░░░░░░░░░░]

🎯 Por Grader
  cucumber        code    85.3%  [████████░░]
  step_coverage   code    71.2%  [███████░░░]
  efficiency      code    79.1%  [███████░░]
  code_quality    model   63.4%  [██████░░░░]
```

### JSON export

```python
reporter = EvalReporter()
reporter.save_json(result, "output/eval_2026-03-10.json")
```

**Estrutura do JSON:**

```json
{
  "suite_name": "nodejs-capability",
  "suite_type": "capability",
  "aggregate": {
    "n_tasks": 50,
    "n_trials_total": 150,
    "success_rate": 0.68,
    "pass_at": {"1": 0.68, "2": 0.898, "3": 0.965},
    "pass_k_all": {"1": 0.68, "2": 0.462, "3": 0.315},
    "by_language": {
      "nodejs": {"n_tasks": 42, "n_success": 32, "success_rate": 0.762}
    },
    "by_grader": {
      "cucumber": 0.853,
      "step_coverage": 0.712,
      "efficiency": 0.791,
      "code_quality": 0.634
    }
  },
  "task_results": [
    {
      "task_id": "vinjatovix_ts-api::Register with valid credentials",
      "language": "nodejs",
      "n_trials": 3,
      "n_successes": 2,
      "success_rate": 0.667,
      "pass_at": {"1": 0.667, "2": 0.889, "3": 1.0},
      "pass_k_all": {"1": 0.667, "2": 0.444, "3": 0.296},
      "grader_scores": {
        "cucumber": 0.95,
        "step_coverage": 0.87,
        "efficiency": 0.79
      },
      "trials": [...]
    }
  ]
}
```

### Alertas automáticos

**Saturação de capability suite** (pass@1 ≥ 95%):
```
⚠️ ALERTA DE SATURAÇÃO
A capability suite atingiu ≥ 95% de sucesso.
Considere graduar para regression suite e criar tasks mais difíceis.
```

**Regressão** (regression suite com pass@1 < 80%):
```
🚨 ALERTA DE REGRESSÃO
A regression suite caiu para XX%!
Verifique mudanças recentes no modelo ou nos agentes.
```

---

## 13. CLI — eval_runner.py

**Arquivo:** `src/eval_runner.py`

```
usage: eval_runner.py [-h] [--suite-type {capability,regression}]
                      [--suite-name] [--trials K]
                      [--filter-lang] [--filter-repo] [--max-tasks]
                      [--no-llm-grader] [--no-coverage-grader]
                      [--model | --model-size | --model-family |
                       --benchmark-valid-coder-families]
                      [--family-tier] [--openrouter-url] [--eval-model]
                      [--max-attempts] [--generation-samples] [--timeout] [--dry-run]
                      [--max-workers] [--output] [--log] [--quiet]
                      dataset
```

### Flags principais

| Flag | Descrição | Default |
|---|---|---|
| `dataset` | Arquivo `.jsonl` com snapshots | — |
| `--suite-type` | `capability` ou `regression` | `capability` |
| `--trials` / `-k` | Trials por task | `1` |
| `--no-llm-grader` | Desativa CodeQualityGrader | — |
| `--no-coverage-grader` | Desativa StepCoverageGrader | — |
| `--filter-lang` | Filtra por linguagem | — |
| `--max-tasks` | Limita número de tasks | — |
| `--model` | Modelo específico | default operacional (`openai/gpt-5-mini`) |
| `--model-size` | `small`, `medium`, `large` ou `all` | — |
| `--model-family` | Família registrada, ex. `qwen2.5-coder` | — |
| `--benchmark-valid-coder-families` | Avalia famílias coder completas | — |
| `--family-tier` | Faixa usada com família/benchmark | `all` |
| `--openrouter-url` | Base URL OpenRouter | `https://openrouter.ai/api/v1` |
| `--eval-model` | Modelo do CodeQualityGrader | mesmo modelo avaliado |
| `--generation-samples` | Best-of-N na geração | `1` |
| `--dry-run` | Pula execução Docker | — |
| `--output` / `-o` | Arquivo JSON de saída | `output/eval_<ts>.json` |

### Comportamento de CI/CD

Quando `--suite-type regression`, o CLI retorna **exit code 1** se `success_rate < 80%`, permitindo integração direta em pipelines CI/CD:

```yaml
# Exemplo: GitHub Actions
- name: Run regression eval
  run: |
    python src/eval_runner.py data/sample.jsonl \
      --suite-type regression \
      --no-llm-grader \
      --trials 3
  # Falha o CI se regression suite abaixo de 80%
```

---

## 14. Guia de uso rápido

### Setup inicial

```bash
# Ativa o ambiente virtual
source venv/bin/activate

# Configure o provider operacional default
export OPENROUTER_API_KEY="sua-chave-aqui"
```

### Primeiro eval (sample dataset, sem LLM grader)

```bash
python src/eval_runner.py data/sample.jsonl \
  --no-llm-grader \
  --output output/first_eval.json
```

### Eval com múltiplas trials (para pass@k)

```bash
python src/eval_runner.py data/sample.jsonl \
  --trials 3 \
  --output output/eval_3trials.json
```

### Eval de regressão (para CI/CD)

```bash
python src/eval_runner.py data/sample.jsonl \
  --suite-type regression \
  --no-llm-grader \
  --trials 1 \
  --quiet
# Exit code 0 = OK, Exit code 1 = regressão detectada
```

### Eval por linguagem

```bash
# Apenas Node.js, 20 tasks
python src/eval_runner.py data/GivenWhenThenVerified.jsonl \
  --filter-lang nodejs \
  --max-tasks 20 \
  --trials 2

# Apenas Java
python src/eval_runner.py data/GivenWhenThenVerified.jsonl \
  --filter-lang java \
  --max-tasks 10
```

### Eval com qualidade de código (requer LLM configurado)

```bash
python src/eval_runner.py data/sample.jsonl \
  --trials 3 \
  --model openai/gpt-5-mini \
  --output output/full_eval.json
```

### Uso programático

```python
from src.eval.suite import EvalSuite
from src.eval.harness import EvaluationHarness
from src.eval.graders.cucumber import CucumberGrader
from src.eval.graders.coverage import StepCoverageGrader
from src.eval.graders.efficiency import EfficiencyGrader
from src.eval.reporter import EvalReporter
from src.core.pipeline import Pipeline

# Setup
suite   = EvalSuite.from_jsonl("data/sample.jsonl")
harness = EvaluationHarness(
    pipeline = pipeline,
    graders  = [CucumberGrader(), StepCoverageGrader(), EfficiencyGrader()],
)

# Executa
result = harness.run_suite(suite, n_trials=3)

# Relatório
reporter = EvalReporter()
reporter.print_report(result)
reporter.save_json(result, "output/eval.json")

# Métricas diretas
print(f"pass@1: {result.aggregate['pass_at'][1]:.1%}")
print(f"pass^3: {result.aggregate['pass_k_all'][3]:.1%}")
```

---

## 15. Roadmap e boas práticas

### 15.1 Roadmap sugerido

```
Fase 1: Baseline (agora)
  ✅ CucumberGrader (determinístico)
  ✅ StepCoverageGrader (análise estática)
  ✅ EfficiencyGrader (transcript)
  ✅ pass@k e pass^k
  ✅ CLI eval_runner.py

Fase 2: Qualidade LLM (próximo)
  → Calibrar CodeQualityGrader com avaliação humana em 20-30 exemplos
  → Adicionar mais dimensões na rubrica (ex.: test isolation, no global state)
  → Criar rubrica específica por linguagem (TypeScript vs Ruby vs Java)

Fase 3: Suites estruturadas
  → Criar capability suite oficial (50-100 tasks balanceadas por linguagem)
  → Criar regression suite (20 tasks que sempre passaram historicamente)
  → Adicionar tasks de edge cases (feature com DataTable, Scenario Outline)

Fase 4: Monitoramento contínuo
  → Integrar ao CI/CD (GitHub Actions)
  → Dashboard de histórico de métricas ao longo do tempo
  → Alertas automáticos de regressão via Slack/email
```

### 15.2 Boas práticas (baseadas no artigo)

#### Comece pequeno

> *"20-50 simple tasks drawn from real failures is a great start."*

```bash
# Não espere o dataset perfeito — comece com o sample.jsonl
python src/eval_runner.py data/sample.jsonl --no-llm-grader
```

#### Leia os transcripts

> *"You won't know if your graders are working well unless you read the transcripts and grades from many trials."*

O JSON exportado contém o `attempts_log` completo de cada trial. Quando uma task falha, o log revela se foi:
- Falha real do agente (erro semântico no código)
- Falha de infraestrutura (Docker timeout)
- Problema no grader (falso negativo no StepCoverageGrader)
- Ambiguidade na task (Gherkin mal especificado)

#### Tasks balanceadas

> *"Test both the cases where a behavior should occur and where it shouldn't."*

Para BrinAI, isso significa incluir na suite:
- Tasks fáceis (step definitions simples, sem parâmetros complexos)
- Tasks difíceis (Scenario Outline, DataTable, múltiplos cenários interdependentes)
- Tasks de edge case (steps com regex complexos, projetos com configuração atípica)

#### Monitore a saturação

```bash
# Se pass@1 estiver ≥ 95% na capability suite:
# → O eval não está gerando sinal útil de melhoria
# → Crie tasks mais difíceis ou graduate para regression

python src/eval_runner.py data/sample.jsonl --suite-type capability
# O reporter emite alerta automático quando saturado
```

#### Não confie apenas no eval

> *"The Swiss Cheese Model: no single evaluation layer catches every issue."*

```
Automated evals  → pré-lançamento e CI/CD
Production logs  → comportamento real pós-lançamento
Manual review    → calibração periódica dos graders LLM
```

---

## Referências

1. **Anthropic Engineering** (2025) — *"Demystifying Evals for AI Agents"*  
   https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents

2. **Chen et al.** (2021) — *"Evaluating Large Language Models Trained on Code"* (Codex paper — fórmula pass@k)  
   https://proceedings.neurips.cc/paper/2019/file/7298332f04ac004a0ca44cc69ecf6f6b-Paper.pdf

3. **Yao et al.** (2024) — *"τ-Bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains"* (pass^k)  
   https://arxiv.org/abs/2406.12045

4. **Anthropic Engineering** (2024) — *"Building Effective Agents"*  
   https://www.anthropic.com/engineering/building-effective-agents

5. **SWE-bench Verified** — benchmark de referência para coding agents  
   https://www.swebench.com/SWE-bench/

---

*Documentação gerada com base na implementação em `src/eval/` e no artigo de referência da Anthropic Engineering.*

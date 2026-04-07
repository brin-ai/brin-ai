# BrinAI — Guia de Uso Correto

## 🎯 Qual comando usar?

### ✅ **RECOMENDADO: `eval_runner.py`** (Avaliação completa com métricas)

```bash
# Uso básico
make eval
make run-eval

# Com múltiplos trials para calcular pass@k
make eval-trials TRIALS=3

# Com filtros
make eval-nodejs
make eval-java
```

**O que você ganha:**
- ✅ Métricas completas: pass@k, pass^k, success rate
- ✅ 4 graders automáticos:
  - `CucumberGrader` → testa se os cenários passam
  - `StepCoverageGrader` → verifica se todos os steps foram implementados
  - `EfficiencyGrader` → avalia número de tentativas
  - `CodeQualityGrader` → análise via LLM (imports, boas práticas, etc.)
- ✅ Relatório rico no console com tabelas
- ✅ JSON estruturado com breakdown por task, trial, grader
- ✅ Alertas de saturação e regressão
- ✅ **Arquivo `output/agents_results.json` com TODAS as métricas**

---

### ⚠️ `main.py` (Execução bruta - SEM graders)

```bash
python3 -B src/main.py data/sample.jsonl --output agent_results.json
```

**Quando usar:**
- Para debug rápido do pipeline
- Quando você só precisa saber se o código foi gerado e executado
- Para testar mudanças nos agentes sem overhead dos graders

**O que você NÃO tem:**
- ❌ Sem métricas pass@k
- ❌ Sem graders (não avalia qualidade do código)
- ❌ Sem relatório estruturado
- ❌ JSON básico apenas com `success: true/false` e métricas brutas do Cucumber

---

## 📊 Estrutura do JSON de saída (`agents_results.json`)

### Com `eval_runner.py`:

```json
{
  "suite_name": "sample",
  "suite_type": "capability",
  "started_at": "2026-04-06T21:30:00",
  "finished_at": "2026-04-06T21:45:00",
  "n_trials": 1,
  "aggregate": {
    "n_tasks": 5,
    "n_trials_total": 5,
    "success_rate": 0.8,
    "pass_at": {"1": 0.8, "2": 0.9},
    "pass_k_all": {"1": 0.8},
    "by_language": {
      "nodejs": {"n_tasks": 3, "n_success": 2, "success_rate": 0.67},
      "java": {"n_tasks": 2, "n_success": 2, "success_rate": 1.0}
    },
    "by_grader": {
      "cucumber": 0.85,
      "step_coverage": 0.9,
      "efficiency": 0.75,
      "code_quality": 0.8
    }
  },
  "task_results": [
    {
      "task_id": "vinjatovix_ts-api_register",
      "language": "nodejs",
      "n_trials": 1,
      "n_successes": 1,
      "success_rate": 1.0,
      "avg_attempts": 1.0,
      "grader_scores": {
        "cucumber": 1.0,
        "step_coverage": 1.0,
        "efficiency": 1.0,
        "code_quality": 0.9
      },
      "trials": [
        {
          "trial_num": 1,
          "passed": true,
          "composite_score": 0.975,
          "attempts": 1,
          "grader_results": {
            "cucumber": {
              "score": 1.0,
              "passed": true,
              "assertions": [
                {"name": "scenarios_passed", "passed": true, "score": 1.0}
              ]
            },
            "code_quality": {
              "score": 0.9,
              "passed": true,
              "assertions": [
                {"name": "imports_valid", "passed": true, "score": 1.0},
                {"name": "no_hardcoded_values", "passed": true, "score": 0.8}
              ]
            }
          },
          "cucumber_metrics": {
            "scenarios": {"total": 1, "passed": 1},
            "steps": {"total": 5, "passed": 5}
          }
        }
      ]
    }
  ]
}
```

### Com `main.py`:

```json
[
  {
    "repository": "vinjatovix_ts-api",
    "scenario_name": "register",
    "success": true,
    "attempts": 1,
    "cucumber_metrics": {
      "scenarios": {"total": 1, "passed": 1},
      "steps": {"total": 5, "passed": 5}
    },
    "model_name": "qwen2.5-coder:14b"
  }
]
```

---

## 🔧 Resumo

| Comando | Arquivo de saída | Métricas | Graders | Quando usar |
|---------|-----------------|----------|---------|-------------|
| `make eval` | `output/agents_results.json` | ✅ Completas | ✅ 4 graders | **Sempre** (produção, benchmarks) |
| `make run` | `agent_results.json` | ❌ Básicas | ❌ Nenhum | Debug rápido |

---

## 🐛 Problema atual nos seus logs

Você está rodando **`main.py`** diretamente, que:
1. Não gera `agents_results.json` (gera `agent_results.json` sem "s")
2. Não tem graders
3. Não tem métricas pass@k

**Solução:** Use `make eval` ou `make run-eval` para ter o arquivo correto com métricas completas!

---

## 📝 Exemplo prático

```bash
# ✅ CORRETO: avaliação completa com métricas
make eval DATASET=data/sample.jsonl

# ✅ Com múltiplos trials
make eval-trials DATASET=data/sample.jsonl TRIALS=3

# ✅ Apenas Node.js
make eval-nodejs

# ⚠️ Debug rápido (sem métricas)
python3 -B src/main.py data/sample.jsonl --dry-run
```

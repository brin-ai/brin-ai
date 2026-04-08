# 📊 Exemplo de Output com Logging de Modelos

Este documento mostra como ficará o output durante a execução com múltiplos modelos.

## 🚀 Início da Execução

```
════════════════════════════════════════════════════════════════════════════════
🚀 MODELO 1/3: qwen2.5-coder:7b
   Provider: ollama | Temperatura: 0.1
   💾 Trajetórias serão salvas em: output/trajectories/qwen2.5-coder_7b/
════════════════════════════════════════════════════════════════════════════════

  ✅ Agentes inicializados com modelo: qwen2.5-coder:7b
  ✅ PlanningAgent | StepsAgent | CorrectionAgent | TrajectorySaver

────────────────────────────────────────────────────────────────────────────────
📂 SNAPSHOT 1/5 | MODELO: qwen2.5-coder:7b
📦 Repositório: agileventures/localsupport
────────────────────────────────────────────────────────────────────────────────

══════════════════════════════════════════════════════════════
🤖  agileventures/localsupport  [ruby]
    🔮 Modelo: qwen2.5-coder:7b
    📁 /path/to/snapshot
    🎯 Cenário: super_admin_can_edit
    🔁 Máx. tentativas: 4
    💾 Trajetória: output/trajectories/qwen2.5-coder_7b/agileventures_localsupport/
══════════════════════════════════════════════════════════════

  ┌─ Tentativa 1/4 [geração] ────────────────────────────────────────
    🎯 Roteando para agente: RUBY
      🎯 Usando agente especializado: UnifiedStepsAgent
    💎 RubyAgent: gerando 6 steps...
    📦 Ruby gems encontradas: 3
    📝 Prefill: 8 linhas
    📄 Código gerado: 45 linhas
    ✅ Código Ruby validado com sucesso
    │  💾 Arquivo salvo: /path/to/steps.rb
    │  💾 Trajetória salva: attempt_01_generation.rb
    │  🔍 Validando sintaxe...
    │  🐳 Executando Docker (3 cmd)...
    │  ✅ PASSOU
  └────────────────────────────────────────────────────────────

────────────────────────────────────────────────────────────────────────────────
📂 SNAPSHOT 2/5 | MODELO: qwen2.5-coder:7b
📦 Repositório: test/another_repo
────────────────────────────────────────────────────────────────────────────────

... (mais execuções) ...

════════════════════════════════════════════════════════════════════════════════
📊 RESUMO DO MODELO: qwen2.5-coder:7b
   ✅ Sucesso: 4/5 (80.0%)
   ❌ Falhas: 1/5
   💾 Trajetórias salvas em: output/trajectories/qwen2.5-coder_7b/
════════════════════════════════════════════════════════════════════════════════
```

---

## 🔄 Próximo Modelo

```
════════════════════════════════════════════════════════════════════════════════
🚀 MODELO 2/3: gemini-2.5-flash
   Provider: gemini | Temperatura: 0.1
   💾 Trajetórias serão salvas em: output/trajectories/gemini-2.5-flash/
════════════════════════════════════════════════════════════════════════════════

  ✅ Agentes inicializados com modelo: gemini-2.5-flash
  ✅ PlanningAgent | StepsAgent | CorrectionAgent | TrajectorySaver

────────────────────────────────────────────────────────────────────────────────
📂 SNAPSHOT 1/5 | MODELO: gemini-2.5-flash
📦 Repositório: agileventures/localsupport
────────────────────────────────────────────────────────────────────────────────

══════════════════════════════════════════════════════════════
🤖  agileventures/localsupport  [ruby]
    🔮 Modelo: gemini-2.5-flash
    📁 /path/to/snapshot
    🎯 Cenário: super_admin_can_edit
    🔁 Máx. tentativas: 4
    💾 Trajetória: output/trajectories/gemini-2.5-flash/agileventures_localsupport/
══════════════════════════════════════════════════════════════

... (execução) ...

════════════════════════════════════════════════════════════════════════════════
📊 RESUMO DO MODELO: gemini-2.5-flash
   ✅ Sucesso: 5/5 (100.0%)
   ❌ Falhas: 0/5
   💾 Trajetórias salvas em: output/trajectories/gemini-2.5-flash/
════════════════════════════════════════════════════════════════════════════════
```

---

## 📊 Resumo Final (após todos os modelos)

```
══════════════════════════════════════════════════════════════
📋  RESUMO FINAL
══════════════════════════════════════════════════════════════
  Total snapshots  : 15
  ✅ Sucesso        : 13
  ❌ Falhou         : 2
  Taxa de sucesso  : 86.7%

  🥒 Scenarios      : 13/15 passed
  🥒 Steps          : 78/90 passed

  ⏱️  Tempo total    : 45m 30s
  📅 Início         : 2026-04-07 14:00:00
  📅 Fim            : 2026-04-07 14:45:30
  💾 Resultados     : output/results.json
  📝 Log            : logs/run_20260407_140000.log

────────────────────────────────────────────────────────────────
📊 RESUMO POR MODELO
────────────────────────────────────────────────────────────────

  🔮 qwen2.5-coder:7b
     Execuções: 5
     Sucesso: 4 (80.0%)
     Falhas: 1
     Média de tentativas: 1.8
     💾 Trajetórias: output/trajectories/qwen2.5-coder_7b/

  🔮 gemini-2.5-flash
     Execuções: 5
     Sucesso: 5 (100.0%)
     Falhas: 0
     Média de tentativas: 1.2
     💾 Trajetórias: output/trajectories/gemini-2.5-flash/

  🔮 qwen2.5-coder:14b
     Execuções: 5
     Sucesso: 4 (80.0%)
     Falhas: 1
     Média de tentativas: 2.0
     💾 Trajetórias: output/trajectories/qwen2.5-coder_14b/

────────────────────────────────────────────────────────────────
══════════════════════════════════════════════════════════════
```

---

## 📁 Estrutura de Trajetórias Criada

```
output/trajectories/
├── qwen2.5-coder_7b/
│   ├── agileventures_localsupport/
│   │   ├── super_admin_can_edit/
│   │   │   ├── attempt_01_generation.rb
│   │   │   ├── attempt_01_generation_meta.json
│   │   │   ├── attempt_01_error.log
│   │   │   ├── attempt_02_correction.rb
│   │   │   ├── attempt_02_correction_meta.json
│   │   │   └── metadata.json
│   │   └── user_login/
│   │       ├── attempt_01_generation.rb
│   │       ├── attempt_01_generation_meta.json
│   │       └── metadata.json
│   └── test_another_repo/
│       └── ... (similar structure)
│
├── gemini-2.5-flash/
│   ├── agileventures_localsupport/
│   │   ├── super_admin_can_edit/
│   │   │   ├── attempt_01_generation.rb
│   │   │   ├── attempt_01_generation_meta.json
│   │   │   └── metadata.json
│   │   └── ... (other scenarios)
│   └── ... (other repos)
│
└── qwen2.5-coder_14b/
    └── ... (similar structure)
```

---

## 🎯 Benefícios da Visualização Clara

### ✅ Fácil Identificação do Modelo Atual
- Banner destacado mostrando qual modelo está rodando
- Cada snapshot mostra claramente o modelo usado
- Path da trajetória exibido para referência

### ✅ Comparação Imediata
- Resumo por modelo após cada execução completa
- Resumo consolidado no final comparando todos os modelos
- Métricas de sucesso e média de tentativas por modelo

### ✅ Rastreabilidade Total
- Cada log mostra o modelo sendo usado
- Path da trajetória sempre visível
- Fácil correlacionar logs com arquivos salvos

### ✅ Análise Post-Mortem
Com os logs claros, você pode:
- Identificar qual modelo teve melhor performance
- Ver quantas tentativas cada modelo precisou em média
- Comparar taxa de sucesso entre modelos
- Navegar direto para as trajetórias salvas

---

## 💡 Casos de Uso

### 1. Durante Execução
```bash
# Rodar com múltiplos modelos
python src/main.py --input data/snapshots.json --model-size all

# Você verá claramente:
# - Qual modelo está rodando (1/7, 2/7, etc)
# - Onde as trajetórias estão sendo salvas
# - Performance de cada modelo em tempo real
```

### 2. Análise Posterior
```bash
# Ver resumo de um modelo específico nos logs
grep "RESUMO DO MODELO: qwen2.5-coder:7b" logs/run_*.log

# Ver trajetórias de um modelo
ls -la output/trajectories/qwen2.5-coder_7b/

# Comparar performance entre modelos
grep "Sucesso:" logs/run_*.log | grep "RESUMO DO MODELO"
```

### 3. Debugging
```bash
# Se um modelo específico falhou muito:
# 1. Olhar o resumo no log
cat logs/run_*.log | grep -A 5 "RESUMO DO MODELO: qwen2.5-coder:7b"

# 2. Ver trajetórias salvas
cd output/trajectories/qwen2.5-coder_7b/
find . -name "*.log" | xargs grep -l "Error"

# 3. Comparar com modelo que funcionou melhor
diff qwen2.5-coder_7b/.../attempt_01.rb \
     gemini-2.5-flash/.../attempt_01.rb
```

---

## ✅ Checklist de Melhorias

- [x] Banner destacado no início de cada modelo
- [x] Modelo exibido em cada snapshot
- [x] Path de trajetória visível em cada execução
- [x] Resumo por modelo após completar todos snapshots
- [x] Resumo consolidado no final comparando modelos
- [x] Média de tentativas por modelo
- [x] Taxa de sucesso por modelo
- [x] Links diretos para trajetórias salvas

---

**Status:** ✅ Implementado e pronto para uso!

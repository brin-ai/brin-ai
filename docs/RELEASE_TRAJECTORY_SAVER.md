# 🚀 BrinAI v2.1 - Trajectory Saver & Model Iteration Fix

## 📋 Resumo

Esta release adiciona sistema completo de salvamento de trajetórias e corrige o bug de iteração de modelos.

## 🎯 Problemas Resolvidos

### 1. ALL_MODELS não executava todos os modelos

**Problema:**
```python
ALL_MODELS: List[ModelConfig] = (
    #SMALL_MODELS + MEDIUM_MODELS + LARGE_MODELS + GEMINI_MODELS
    SMALL_MODELS + GEMINI_MODELS  # ❌ Linha comentada!
)
```

Quando o usuário passava `--model-size all`, o sistema executava apenas SMALL_MODELS + GEMINI_MODELS, ignorando MEDIUM e LARGE.

**Solução:**
```python
ALL_MODELS: List[ModelConfig] = (
    SMALL_MODELS + MEDIUM_MODELS + LARGE_MODELS + GEMINI_MODELS  # ✅ Todos!
)
```

Agora todos os modelos configurados são executados quando `--model-size all` é especificado.

---

### 2. Faltava salvamento de step definitions para análise posterior

**Problema:**
Os step definitions eram gerados e validados mas não eram salvos para análise posterior. Era impossível:
- Comparar diferentes tentativas do mesmo cenário
- Analisar evolução entre tentativas 1→2→3→4
- Debugar por que uma correção funcionou ou não
- Fazer análise post-mortem de falhas
- Comparar performance entre modelos diferentes

**Solução:**
Criado sistema completo de salvamento de trajetórias:

#### Nova Classe: `TrajectorySaver`

**Estrutura de diretórios:**
```
output/
  trajectories/
    {model_name}/                    # Ex: qwen2.5-coder_14b
      {repository}/                  # Ex: agileventures_localsupport
        {scenario_id}/               # Ex: user_login_scenario
          attempt_01_generation.ts   # Código da tentativa 1
          attempt_01_generation_meta.json
          attempt_02_correction.ts   # Código da tentativa 2 (corrigido)
          attempt_02_correction_meta.json
          attempt_02_error.log       # Log de erro que motivou correção
          attempt_03_regeneration.ts # Código regenerado (ciclo detectado)
          attempt_03_error.log
          metadata.json              # Resultado final completo
```

**O que é salvo:**

1. **Cada tentativa de geração/correção:**
   - Código completo gerado
   - Metadata (timestamp, linhas, caracteres, agente usado)
   - Extensão correta (.ts, .rb, .java)

2. **Error logs:**
   - Log completo de erro que causou falha
   - Salvo quando validação/Docker falha
   - Permite análise de por que correção foi necessária

3. **Metadata final:**
   - Resultado completo do pipeline
   - Métricas Cucumber
   - Effectiveness metrics
   - Info de trajetória (modelo, repo, cenário)

**APIs disponíveis:**

```python
from src.core.trajectory_saver import TrajectorySaver

saver = TrajectorySaver()

# Salvar tentativa
saver.save_attempt(
    model_name="qwen2.5-coder:14b",
    repository="test/repo",
    scenario_name="user_login",
    language="nodejs",
    attempt=1,
    phase="generation",  # "generation", "correction", "regeneration"
    code=generated_code,
    file_extension=".ts",
    metadata={"agent": "UnifiedStepsAgent"}
)

# Salvar error log
saver.save_error_log(
    model_name="qwen2.5-coder:14b",
    repository="test/repo",
    scenario_name="user_login",
    attempt=2,
    error_log=docker_output
)

# Salvar resultado final
saver.save_final_result(
    model_name="qwen2.5-coder:14b",
    repository="test/repo",
    scenario_name="user_login",
    result=pipeline_result
)

# Listar tentativas de um cenário
attempts = saver.list_attempts(
    model_name="qwen2.5-coder:14b",
    repository="test/repo",
    scenario_name="user_login"
)

# Obter sumário geral
summary = saver.get_trajectory_summary()
# {
#   "total_trajectories": 42,
#   "by_model": {"qwen2.5-coder_14b": 20, "gemini-2.5-flash": 22},
#   "by_repository": {"repo1": 10, "repo2": 32}
# }
```

---

## 🔧 Mudanças no Pipeline

### `Pipeline.run()` agora salva automaticamente

**Linha 273:** Após gerar/corrigir código:
```python
if self.current_model_name:
    self.trajectory_saver.save_attempt(
        model_name=self.current_model_name,
        repository=repo,
        scenario_name=snapshot.get("scenario_name", "unknown"),
        language=lang,
        attempt=attempt,
        phase=phase,  # "generation", "correction", "regeneration"
        code=current_code,
        file_extension=file_ext,
        metadata={
            "target_file": plan.target_file,
            "timestamp": datetime.now().isoformat(),
            "code_lines": len(current_code.splitlines()),
            "code_chars": len(current_code),
        }
    )
```

**Linha 354:** Após falha de validação:
```python
if self.current_model_name:
    self.trajectory_saver.save_error_log(
        model_name=self.current_model_name,
        repository=repo,
        scenario_name=snapshot.get("scenario_name", "unknown"),
        attempt=attempt,
        error_log=syntax_error_log,
    )
```

**Linha 480:** Após execução Docker com falha:
```python
if not passed and self.current_model_name:
    self.trajectory_saver.save_error_log(
        model_name=self.current_model_name,
        repository=repo,
        scenario_name=snapshot.get("scenario_name", "unknown"),
        attempt=attempt,
        error_log=error_log,
    )
```

**Linha 537:** Ao final do pipeline:
```python
if self.current_model_name:
    self.trajectory_saver.save_final_result(
        model_name=self.current_model_name,
        repository=repo,
        scenario_name=snapshot.get("scenario_name", "unknown"),
        result=result,
    )
```

### `main.py` define nome do modelo

**Linha 188:**
```python
pipeline.set_model_name(model_config.model_name)
```

Isso garante que todas as trajetórias sejam associadas ao modelo correto.

---

## 📊 Benefícios

### Para Debugging

**Antes:**
```
❌ Tentativa 3 falhou com erro de sintaxe
💭 Que código foi gerado? Não sabemos...
💭 Por que falhou? Precisaria rodar de novo...
💭 Como comparar com tentativa 2? Impossível...
```

**Agora:**
```
✅ Tentativa 3 salva em output/trajectories/qwen2.5-coder_14b/repo/scenario/
   - attempt_03_correction.ts (código completo)
   - attempt_03_error.log (erro exato)
   - attempt_03_correction_meta.json (timestamp, linhas, etc)

📊 Posso comparar:
   - diff attempt_02_correction.ts attempt_03_correction.ts
   - cat attempt_03_error.log | grep "SyntaxError"
   - jq '.code_lines' attempt_*_meta.json
```

### Para Análise de Performance

**Antes:**
```
💭 Qual modelo gera melhor código?
💭 Quantas tentativas em média cada modelo precisa?
💭 Quais padrões de erro são mais comuns?
→ Impossível responder sem dados salvos
```

**Agora:**
```python
# Análise automática possível:
summary = saver.get_trajectory_summary()

# Por modelo
for model, count in summary['by_model'].items():
    attempts = saver.list_attempts(..., model_name=model, ...)
    avg_attempts = sum(a['attempt'] for a in attempts) / len(attempts)
    print(f"{model}: {avg_attempts:.1f} tentativas em média")

# Comparar tamanho de código gerado
for attempt in attempts:
    metadata = json.loads(Path(attempt['metadata_file']).read_text())
    print(f"Tentativa {attempt['attempt']}: {metadata['code_lines']} linhas")
```

### Para Research

Agora temos dados completos para publicar:
- Trajetórias completas de geração multi-tentativa
- Comparação entre 7 modelos diferentes
- Análise de estratégias de correção
- Métricas de effectiveness por tentativa

---

## 🧪 Testes

Criado `test_trajectory_saver.py` que valida:

✅ Salvamento de tentativas  
✅ Salvamento de error logs  
✅ Salvamento de metadata final  
✅ Listagem de tentativas  
✅ Sumário de trajetórias  
✅ Sanitização de nomes (evita problemas com `/`, `:`, etc)  

**Como rodar:**
```bash
python test_trajectory_saver.py
```

---

## 📁 Arquivos Modificados

### Novos
- `src/core/trajectory_saver.py` (350 linhas)
- `test_trajectory_saver.py` (200 linhas)
- `RELEASE_TRAJECTORY_SAVER.md` (este arquivo)

### Modificados
- `src/core/pipeline.py`:
  - Linha 12: Import TrajectorySaver
  - Linha 93-96: Inicializa trajectory_saver
  - Linha 98-99: Método set_model_name()
  - Linhas 273-289: Salva tentativas
  - Linha 354-362: Salva error log (validação)
  - Linha 480-488: Salva error log (Docker)
  - Linha 537-543: Salva metadata final

- `src/core/model_config.py`:
  - Linha 109: Descomentada ALL_MODELS completo

- `src/main.py`:
  - Linha 188-189: Define model_name no pipeline

---

## 🎯 Próximos Passos

Com trajetórias sendo salvas, podemos agora:

1. **Análise de qualidade:**
   - Scripts para comparar código gerado vs original
   - Métricas de similaridade entre tentativas
   - Identificar padrões de erro recorrentes

2. **Visualização:**
   - Dashboard mostrando evolução de tentativas
   - Gráficos de performance por modelo
   - Heatmaps de taxa de sucesso

3. **Auto-melhoria:**
   - Usar trajetórias passadas para few-shot learning
   - Detectar padrões de erro e adicionar validações
   - Refinar prompts baseado em erros comuns

4. **Research:**
   - Publicar dataset de trajetórias
   - Comparar com outros sistemas (SWE-Agent, Devin)
   - Análise de custo/qualidade por modelo

---

## ✅ Checklist de Validação

- [x] TrajectorySaver implementado e testado
- [x] Pipeline integrado com trajectory_saver
- [x] main.py define model_name corretamente
- [x] ALL_MODELS incluindo todos os modelos
- [x] Sintaxe validada com py_compile
- [x] Testes passando (test_trajectory_saver.py)
- [x] Estrutura de diretórios correta
- [x] Metadata JSON válido
- [x] Sanitização de nomes funcionando
- [x] Documentação completa

---

## 🔍 Exemplo Real

Após executar:
```bash
python src/main.py \
    --input data/snapshots.json \
    --model-size all \
    --max-attempts 4
```

Estrutura criada:
```
output/trajectories/
├── qwen2.5-coder_7b/
│   └── agileventures_localsupport/
│       └── super_admin_can_edit/
│           ├── attempt_01_generation.rb
│           ├── attempt_01_generation_meta.json
│           ├── attempt_01_error.log
│           ├── attempt_02_correction.rb
│           ├── attempt_02_correction_meta.json
│           ├── attempt_02_error.log
│           ├── attempt_03_regeneration.rb
│           ├── attempt_03_regeneration_meta.json
│           └── metadata.json
├── qwen2.5-coder_14b/
│   └── ... (mesma estrutura)
├── codellama_13b/
│   └── ... (mesma estrutura)
└── gemini-2.5-flash/
    └── ... (mesma estrutura)
```

Agora podemos:
```bash
# Ver diferença entre tentativas
diff output/trajectories/qwen2.5-coder_7b/.../attempt_01_generation.rb \
     output/trajectories/qwen2.5-coder_7b/.../attempt_02_correction.rb

# Ver erro que motivou correção
cat output/trajectories/qwen2.5-coder_7b/.../attempt_01_error.log

# Comparar mesmo cenário entre modelos
diff output/trajectories/qwen2.5-coder_7b/.../attempt_01_generation.rb \
     output/trajectories/gemini-2.5-flash/.../attempt_01_generation.rb
```

---

**Data:** 2025-01-XX  
**Versão:** 2.1  
**Status:** ✅ Completo e testado

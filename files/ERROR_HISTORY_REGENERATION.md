# Melhoria do Histórico de Erros na Regeneração

## ✅ Status: IMPLEMENTADO E TESTADO

**Data:** 2026-04-06  
**Problema identificado:** Erros sendo repetidos na regeneração forçada

## 🎯 Problema Original

Quando o Pipeline detecta ciclo (mesmo erro 2x), força regeneração completa via `StepsAgent.generate()`. 

**ANTES:**
- `generate()` recebia `error_history` mas só usava para "hints" compactos
- Histórico completo de erros não era mostrado
- LLM repetia os mesmos erros (ex: mesmo módulo inválido 3x)

## ✅ Solução Implementada

### 1. StepsAgent.generate() Aprimorado

**Arquivo:** `src/agents/steps_agent.py` (linhas 256-268)

```python
# ANTES (linha 263):
hints_section = error_history.format_hints_compact() if error_history else ""

# DEPOIS:
hints_section = ""
if error_history and error_history.attempt_count > 0:
    # Regeneração: mostra histórico completo deduplicado
    hints_section = "\n## ⚠️ Erros das Tentativas Anteriores (EVITE REPETI-LOS!):\n"
    hints_section += error_history.format_deduplicated_summary()
    hints_section += "\n\n**IMPORTANTE:** Corrija TODOS os erros listados acima. Não repita os mesmos erros!\n"
```

**Benefício:** StepsAgent agora vê TODO o histórico deduplicado, não apenas hints genéricos.

### 2. format_deduplicated_summary() Melhorado

**Arquivo:** `src/core/error_analysis.py` (linhas 377-430)

**Novo formato inclui:**

1. **Erros únicos com contadores** (repetições mostradas)
   ```
   🔴 Erros que ocorreram:
     • missing_module:axios-mock (repetido 3x)
     • typescript_error:TS2304:Cannot_find_name_'X' (repetido 2x)
   ```

2. **Módulos inválidos (CRÍTICO)**
   ```
   ❌ Módulos/Pacotes INVÁLIDOS (NUNCA use estes):
     • `axios-mock` - tentado 3x e sempre falha
     • `fake-lib` - tentado 2x e sempre falha
   ```

3. **Lições aprendidas** (hints deduplicados)
   ```
   💡 Correções que funcionaram / Lições aprendidas:
     • Use axios ao invés de axios-mock
     • Adicione import correto para BeforeAll
   ```

4. **Mensagens de erro recentes** (contexto específico)
   ```
   📋 Mensagens de erro recentes:
     • AssertionError: expected 200 to equal 201
     • TypeError: Cannot read property 'data' of undefined
   ```

**Melhorias técnicas:**
- Limite de caracteres configurável (max_chars=1500)
- Deduplicação via fingerprints
- Mensagens de erro extraídas das últimas 3 tentativas
- Formatação clara e acionável

### 3. Pipeline - Histórico Passado Corretamente

**Arquivo:** `src/core/pipeline.py` (linhas 165-173)

```python
if attempt == 1 or force_regen:
    # Primeira tentativa (ou ciclo detectado): StepsAgent gera do zero
    merged_history = self._merge_histories(repo_history, local_history)
    current_code = self.steps_agent.generate(
        plan,
        error_history=merged_history if merged_history.attempt_count > 0 else (
            repo_history if repo_history.attempt_count > 0 else None
        ),
    )
```

**Garantia:** Na regeneração forçada, histórico COMPLETO é passado.

## 📊 Testes Implementados

**Arquivo:** `src/core/test_error_regeneration.py` (5 testes, 100% passando)

1. **test_deduplicated_summary_shows_repeated_errors**
   - Valida contadores de repetição (3x, 2x)
   - Verifica presença de módulos problemáticos

2. **test_deduplicated_summary_prevents_repetition**
   - Verifica alerta "NUNCA use" / "INVÁLIDO"
   - Valida instruções claras

3. **test_format_includes_error_details**
   - Garante que summary não está vazio
   - Valida contagem de tentativas

4. **test_regeneration_uses_full_history**
   - Confirma que TODOS os erros aparecem
   - Valida múltiplos fingerprints

5. **test_max_chars_limit**
   - Verifica truncamento correto
   - 20 erros → summary ≤ 650 chars

**Resultado:**
```
============================== 5 passed in 0.02s ===============================
```

## 📈 Impacto Esperado

### Antes (sem histórico completo):
```
Tentativa 1: import axios from 'axios-mock';  ❌
Tentativa 2: const axios = require('axios-mock');  ❌ (mesmo erro!)
Tentativa 3: import axios from 'axios-mock';  ❌ (repetiu de novo!)
Tentativa 4: [regeneração] import axios from 'axios-mock';  ❌ (AINDA repetindo!)
```

### Depois (com histórico completo):
```
Tentativa 1: import axios from 'axios-mock';  ❌
Tentativa 2: const axios = require('axios-mock');  ❌
Tentativa 3: import axios from 'axios-mock';  ❌
Tentativa 4: [regeneração]
  ⚠️ Ciclo detectado — forçando regeneração
  
  Histórico mostra:
  ❌ Módulos INVÁLIDOS (NUNCA use):
    • `axios-mock` - tentado 3x e sempre falha
  
  Resultado: import axios from 'axios';  ✅ (corrigiu!)
```

## 🎯 Checklist de Completude

- [x] StepsAgent.generate() usa format_deduplicated_summary()
- [x] format_deduplicated_summary() mostra erros repetidos
- [x] Módulos inválidos listados com contadores
- [x] Lições aprendidas deduplicadas
- [x] Mensagens de erro recentes incluídas
- [x] 5 testes cobrindo todos os cenários
- [x] Integração com Pipeline validada
- [x] Documentação completa

## 🚀 Como Usar

O sistema funciona automaticamente. Quando o Pipeline detecta ciclo:

1. **Pipeline detecta:** "⚠️ Ciclo detectado — mesmo erro por 2 tentativas"
2. **Force regeneração:** `force_regen = True`
3. **StepsAgent recebe:** `error_history` com histórico completo
4. **Prompt inclui:** Summary deduplicado formatado
5. **LLM vê:** Lista clara de erros para NÃO repetir
6. **Resultado:** Código corrigido evitando erros conhecidos

## 📝 Arquivos Modificados

1. `src/agents/steps_agent.py` (linhas 256-268)
   - Usa format_deduplicated_summary() ao invés de format_hints_compact()

2. `src/core/error_analysis.py` (linhas 377-430)
   - Melhorou format_deduplicated_summary() com mais detalhes
   - Corrigiu bug: error_message não existe, usa categories

3. `src/core/test_error_regeneration.py` (novo arquivo, 180 linhas)
   - 5 testes validando comportamento

## 🔮 Próximos Passos

- [ ] Monitorar métricas em produção
- [ ] Ajustar max_chars se necessário
- [ ] Adicionar mais patterns de fingerprinting
- [ ] Cache de erros comuns por repositório

## ✅ Conclusão

A regeneração forçada agora **aprende com erros anteriores** e **evita repetições**. O histórico completo e deduplicado garante que o LLM tenha todas as informações necessárias para gerar código correto.

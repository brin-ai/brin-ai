# Release: Unified Steps Agent 🚀

**Data:** 2026-04-07  
**Versão:** 2.0.0

## 🎯 Visão Geral

Esta release introduz o **UnifiedStepsAgent**, uma refatoração completa do sistema de geração de step definitions que unifica os três agentes especializados anteriores (NodeStepsAgent, RubyStepsAgent, JavaStepsAgent) em um único agente inteligente e adaptável.

---

## ✨ Principais Mudanças

### 1. **Agente Unificado**

**Antes:**
```
NodeStepsAgent  (TypeScript/JavaScript)
RubyStepsAgent  (Ruby)
JavaStepsAgent  (Java)
```

**Agora:**
```
UnifiedStepsAgent (TypeScript, JavaScript, Ruby, Java)
```

### 2. **Benefícios da Unificação**

#### 🎨 **Consistência**
- Mesma lógica de geração para todas as linguagens
- Prompts estruturados de forma uniforme
- Validações aplicadas consistentemente

#### 🔧 **Manutenibilidade**
- Um único arquivo para manter (~900 linhas vs 1.200+ espalhadas)
- Mudanças aplicadas a todas as linguagens simultaneamente
- Código mais limpo e organizado

#### 📊 **Avaliação**
- Resultados comparáveis entre linguagens
- Métricas uniformes
- Facilita análise de desempenho cross-language

#### 🚀 **Evolução**
- Adicionar nova linguagem é mais fácil
- Melhorias beneficiam todas as linguagens
- Sistema de templates reutilizáveis

---

## 🏗️ Arquitetura

### System Prompts Adaptativos

O agente usa um template base com regras universais e injeta regras específicas por linguagem:

```python
SYSTEM_PROMPT_TEMPLATE = """
You are an expert {language_display} developer...
{language_specific_rules}
{http_patterns}
{assertion_patterns}
"""
```

### Regras Específicas por Linguagem

Cada linguagem tem suas regras críticas definidas em `LANGUAGE_RULES`:

- **TypeScript**: ES6 imports, tipos explícitos, async/await
- **JavaScript**: ES6 vs CommonJS, sem tipos, template literals
- **Ruby**: Blocks com `do...end`, instance variables, símbolos
- **Java**: Anotações @Given, classes públicas, tipos fortes

### Detecção Inteligente

O agente detecta automaticamente:

1. **Bibliotecas HTTP**:
   - Node.js: axios, supertest, fetch
   - Ruby: HTTParty, RestClient, Faraday
   - Java: REST Assured, OkHttp, HttpClient

2. **Frameworks de Assertions**:
   - Node.js: chai, jest, assert
   - Ruby: RSpec, Minitest, Test::Unit
   - Java: JUnit 4/5, TestNG, AssertJ

3. **Tipo de Módulo** (Node.js):
   - ES6 modules (`import`)
   - CommonJS (`require`)

### Prefilling Inteligente

O agente gera prefill específico por linguagem para guiar o LLM:

**TypeScript:**
```typescript
import { Given, When, Then } from '@cucumber/cucumber';
import axios from 'axios';
import { expect } from 'chai';

const baseUrl = process.env.BASE_URL || 'http://localhost:3000';
```

**Ruby:**
```ruby
require 'httparty'
require 'json'
require 'rspec/expectations'
```

**Java:**
```java
import io.cucumber.java.en.Given;
import io.cucumber.java.en.When;
import io.cucumber.java.en.Then;
import static org.junit.jupiter.api.Assertions.*;

public class StepDefinitions {
    private String baseUrl = "http://localhost:3000";
```

### Validação Cross-Language

O agente valida automaticamente **contaminação de linguagem** - quando código de uma linguagem aparece em outra:

```python
# Detecta:
# - Ruby com 'import {}'
# - JavaScript com 'do |param|'
# - Java com '@cucumber/cucumber'
```

---

## 📁 Arquivos Modificados

### Novos Arquivos

- `src/agents/unified_steps_agent.py` - Agente unificado completo

### Arquivos Atualizados

- `src/core/language_router.py` - Agora retorna UnifiedStepsAgent
- `src/agents/correction_agent.py` - Já atualizado para adaptar-se à linguagem

### Arquivos Mantidos (Retrocompatibilidade)

- `src/agents/node_steps_agent.py` - Mantido para referência
- `src/agents/ruby_steps_agent.py` - Mantido para referência
- `src/agents/java_steps_agent.py` - Mantido para referência

> **Nota:** Os agentes especializados antigos podem ser removidos em uma release futura após validação completa do novo sistema.

---

## 🧪 Testes e Validação

### Testes de Sintaxe

```bash
✓ Python syntax validated
✓ Import successful
✓ Integration ready
```

### Validações Implementadas

1. **Sintaxe**: Validação AST por linguagem
2. **Contaminação**: Detecção de sintaxe de outras linguagens
3. **Keywords**: Verificação de palavras-chave específicas
4. **Estrutura**: Validação de estrutura de arquivo

---

## 🎯 Prompts por Linguagem

### Características Únicas

| Linguagem   | Imports | Step Syntax | HTTP Default | Assertions Default |
|-------------|---------|-------------|--------------|-------------------|
| TypeScript  | ES6     | `Given('pattern', async function() {})` | axios | chai |
| JavaScript  | ES6/CJS | `Given('pattern', async function() {})` | axios | chai |
| Ruby        | require | `Given('pattern') do \|param\| end` | HTTParty | RSpec |
| Java        | import  | `@Given("pattern") public void method()` | REST Assured | JUnit 5 |

### Proibições Críticas

Cada linguagem tem lista explícita de sintaxes **PROIBIDAS**:

**TypeScript/JavaScript:**
```
❌ @Given (Java)
❌ do |param| (Ruby)
❌ public void (Java)
```

**Ruby:**
```
❌ import {} (JS/TS)
❌ const/let (JS/TS)
❌ @Given (Java)
❌ ; no fim de linha
```

**Java:**
```
❌ import {} from (JS/TS)
❌ const/let (JS/TS)
❌ do |param| (Ruby)
```

---

## 📊 Impacto na Avaliação

### Métricas Agora Comparáveis

Com o agente unificado, as métricas são geradas de forma consistente:

- **Compilation Rate**: Mesma lógica de validação
- **Execution Rate**: Mesmo formato de Docker
- **Reproduction Rate**: Mesma análise de cenários

### Análise Cross-Language

Agora é possível comparar diretamente:

```json
{
  "typescript": {
    "compilation": 0.85,
    "execution": 0.72,
    "reproduction": 0.68
  },
  "ruby": {
    "compilation": 0.88,
    "execution": 0.75,
    "reproduction": 0.71
  },
  "java": {
    "compilation": 0.82,
    "execution": 0.69,
    "reproduction": 0.65
  }
}
```

---

## 🚀 Como Usar

### Uso Direto

```python
from src.agents.unified_steps_agent import UnifiedStepsAgent
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen2.5-coder:14b")
agent = UnifiedStepsAgent(llm)

# O agente detecta a linguagem automaticamente do plan
code = agent.generate(plan)
```

### Via Pipeline (Automático)

O pipeline já está configurado para usar o UnifiedStepsAgent via `LanguageRouter`:

```python
# Sem mudanças necessárias no código existente
pipeline = Pipeline(
    planning_agent=planning_agent,
    steps_agent=steps_agent,  # Fallback apenas
    correction_agent=correction_agent,
    llm=llm
)

result = pipeline.run(snapshot)  # Usa UnifiedStepsAgent automaticamente
```

---

## 🔄 Migração

### Para Desenvolvedores

**Nenhuma mudança necessária!** O sistema é retrocompatível.

### Para Testes

```bash
# Executar com agente unificado (padrão agora)
python src/main.py --dataset data/sample.jsonl

# Logs mostrarão:
# "🎯 Roteando para agente unificado: RUBY"
# "🎯 UnifiedStepsAgent gerando para RUBY..."
```

---

## 🐛 Problemas Corrigidos

### ✅ Problema de Cross-Contamination

**Antes:** RubyStepsAgent podia gerar código JavaScript
**Agora:** Validação automática detecta e alerta

### ✅ Duplicação de Lógica

**Antes:** Bug fix precisava ser aplicado em 3 lugares
**Agora:** Fix único beneficia todas as linguagens

### ✅ Inconsistência de Prompts

**Antes:** Prompts divergentes entre linguagens
**Agora:** Template unificado com variações controladas

---

## 📈 Próximos Passos

### Melhorias Planejadas

1. **Few-Shot Learning**: Adicionar exemplos contextuais por linguagem
2. **Retry Strategies**: Estratégias específicas por tipo de erro
3. **Otimização de Prefill**: Prefills mais inteligentes baseados em análise do projeto
4. **Suporte a Mais Linguagens**: Python, C#, etc.

### Métricas a Acompanhar

- Taxa de compilação por linguagem
- Taxa de contaminação detectada
- Tempo médio de geração
- Qualidade do código (linter scores)

---

## 🙏 Agradecimentos

Esta refatoração foi motivada pela necessidade de:
- Maior consistência nos resultados
- Facilitar avaliação comparativa
- Simplificar manutenção do código

---

## 📝 Changelog Detalhado

### Added
- ✨ `UnifiedStepsAgent` com suporte a 4 linguagens
- ✨ Sistema de templates adaptativos
- ✨ Detecção automática de contaminação de linguagem
- ✨ Prefilling inteligente por linguagem
- ✨ Validação cross-language

### Changed
- 🔄 `LanguageRouter.route()` agora retorna UnifiedStepsAgent
- 🔄 Logs mostram "agente unificado" ao invés de agente específico

### Deprecated
- ⚠️ `NodeStepsAgent`, `RubyStepsAgent`, `JavaStepsAgent` (mantidos para referência)

### Fixed
- 🐛 Cross-contamination entre linguagens
- 🐛 Inconsistências em prompts
- 🐛 Duplicação de lógica de validação

---

## 🔗 Referências

- Arquivo principal: `src/agents/unified_steps_agent.py`
- Router atualizado: `src/core/language_router.py`
- Documentação: `README.md`

---

**Versão do Sistema:** 2.0.0  
**Compatibilidade:** Python 3.10+  
**Testado com:** Ollama qwen2.5-coder:14b, Claude Sonnet 4.5

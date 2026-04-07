# Plano de Melhorias - Análise de Logs

## 📊 Análise dos Logs (2026-04-06)

### 🔴 Problemas Identificados

#### 1. **Alta Taxa de "Categoria Desconhecida"**
- **Evidência:** Múltiplas ocorrências de `🔎 Categoria do erro: desconhecida`
- **Impacto:** ErrorAnalysis não está capturando todos os tipos de erro
- **Causa Raiz:** Patterns de regex limitados, logs complexos não parseados

#### 2. **Erros de Runtime Comuns Não Prevenidos**
```
TypeError: supertest is not a function
TypeError: Cannot read properties of undefined (reading 'address')
LoadError: cannot load such file -- sqlite3
```
- **Problema:** Erros óbvios que poderiam ser detectados antes da execução
- **Oportunidade:** Validação estática de imports e uso de APIs

#### 3. **100% de Taxa de Falha em Alguns Casos**
- **Evidência:** 4/4 tentativas falhando no mesmo repositório
- **Causa:** 
  - Alucinações (APIs/módulos inventados)
  - Falta de compreensão do contexto do projeto
  - Análise de erro inadequada levando a correções ineficazes

#### 4. **Compilação vs Execução Mal Distinguidas**
- **Evidência:** `✓ Compilação: ✗` e `✓ Compilação: ✓` seguido de falha
- **Problema:** Distinção entre erro de compilação e execução não é clara nos logs
- **Impacto:** Correções podem focar no problema errado

#### 5. **Logs Docker Poluídos**
```
ts-api-mongo-test | {"t":{"$date":"2026-04-06T12:32:41.405+00:00"}...
```
- **Problema:** Logs do MongoDB/infra misturados com erros de teste
- **Impacto:** Dificulta análise e aumenta tokens consumidos

---

## 🎯 Melhorias Propostas

### **Prioridade ALTA** 🔥

#### 1. **Validador de Sintaxe Pré-Execução**
**Objetivo:** Detectar erros óbvios antes de executar Docker

**Implementação:**
- Parser AST leve para cada linguagem
- Validações:
  - ✅ Parênteses/chaves balanceadas
  - ✅ Ponto-vírgula ausente (JS/Java)
  - ✅ Indentação inválida (Python/Ruby)
  - ✅ Imports malformados
  - ✅ Strings não fechadas

**Benefícios:**
- Economia de ~30s por tentativa (tempo de Docker)
- Menos tentativas desperdiçadas
- Feedback imediato para correção

**Arquivo:** `src/core/syntax_validator.py`

#### 2. **Melhoria da Análise de Logs**
**Objetivo:** Reduzir "categoria desconhecida" de 50%+ para <10%

**Implementação:**
- **Novos patterns de erro:**
  ```python
  # Docker build errors
  (r"Error response from daemon: (.+)", "docker_error")
  
  # Node/npm runtime
  (r"UnhandledPromiseRejectionWarning: (.+)", "promise_rejection")
  (r"Error: listen EADDRINUSE (.+)", "port_in_use")
  
  # Java runtime
  (r"java\.lang\.(\w+): (.+)", "java_runtime_error")
  (r"at (.+?)\((.+?):(\d+)\)", "java_stack_trace")
  
  # Ruby runtime
  (r"from (.+?):(\d+):in `(.+?)'", "ruby_stack_trace")
  (r"Did you mean\?  (.+)", "ruby_suggestion")
  ```

- **Log cleaning:** Filtrar logs de infra (MongoDB, Redis, etc)
- **Estruturação melhor:** Separar claramente compilation vs execution vs test errors

**Arquivo:** `src/core/error_analysis.py` (expandir patterns)

#### 3. **Detecção de Alucinações**
**Objetivo:** Identificar quando LLM inventa APIs/módulos inexistentes

**Implementação:**
```python
class HallucinationDetector:
    def check_imports(self, code: str, project_knowledge: ProjectKnowledge) -> List[str]:
        """
        Verifica se imports são válidos.
        
        Returns: Lista de módulos potencialmente alucinados
        """
        detected_imports = extract_imports(code)
        
        hallucinations = []
        for module in detected_imports:
            # 1. Check se está em dependencies
            if not in_dependencies(module, project_knowledge):
                # 2. Check se é built-in
                if not is_builtin(module, language):
                    # 3. Check se foi tentado antes e falhou
                    if module in error_history.missing_modules:
                        hallucinations.append(module)
        
        return hallucinations
```

**Integração:**
- Executar ANTES de salvar arquivo
- Se detectar alucinações: prompt adicional "AVISO: X não existe, use Y"
- Logging: marcar tentativas com alucinações

**Arquivo:** `src/core/hallucination_detector.py`

---

### **Prioridade MÉDIA** 🟡

#### 4. **Validação Específica por Linguagem**

**Node.js/TypeScript:**
```python
class NodeValidator:
    def validate(self, code: str) -> List[ValidationError]:
        - Supertest: deve ser `import request from 'supertest'` (default export)
        - Chai: expect deve vir de '@cucumber/cucumber' ou 'chai'
        - Async/await: steps devem ser async se usarem await
        - Variáveis this.*: devem estar em World/context
```

**Java:**
```python
class JavaValidator:
    def validate(self, code: str) -> List[ValidationError]:
        - Imports: package correto (io.cucumber.java.en.*)
        - Classes: devem ter nome válido
        - Methods: assinatura correta (void, public, throws Exception)
        - RestAssured: import static correto
```

**Ruby:**
```python
class RubyValidator:
    def validate(self, code: str) -> List[ValidationError]:
        - Requires: gems instalados
        - Capybara: métodos corretos (visit, fill_in, click_button)
        - RSpec: expectations corretas
```

**Arquivo:** `src/core/language_validators/`

#### 5. **Melhoria na Coleta de Logs Docker**

**Objetivo:** Logs mais limpos e estruturados

**Implementação:**
```python
class DockerLogParser:
    def parse(self, raw_log: str) -> StructuredLog:
        """
        Separa log em seções:
        - build: erros de compilação
        - infra: MongoDB, Redis, etc (ignorar)
        - test: output de testes
        - errors: stack traces
        """
        
        sections = {
            'build_errors': [],
            'test_output': [],
            'stack_traces': [],
            'summary': None
        }
        
        # Filtrar logs de infra
        lines = [l for l in raw_log.split('\n') 
                 if not is_infra_log(l)]
        
        # Classificar linhas
        for line in lines:
            if 'Error:' in line or 'error TS' in line:
                sections['build_errors'].append(line)
            elif 'at ' in line and '.ts:' in line:
                sections['stack_traces'].append(line)
            # ...
        
        return sections
```

**Benefícios:**
- ErrorAnalysis recebe log limpo
- Menos tokens em prompts
- Análise mais precisa

**Arquivo:** `src/core/docker_runner.py` (melhorar parse)

---

### **Prioridade BAIXA** 🟢

#### 6. **Cache de Padrões de Erro por Repositório**
- Armazenar erros comuns de cada repositório
- Reutilizar conhecimento entre snapshots

#### 7. **Sugestões Proativas**
- Se detectar padrão conhecido: "Repositório X sempre precisa de Y"
- Injetar no prompt: "⚠️ Este projeto usa supertest como default export"

#### 8. **Métricas Avançadas**
```python
metrics = {
    'hallucination_rate': 0.15,  # 15% dos erros são alucinações
    'syntax_errors_preventable': 0.30,  # 30% poderiam ser evitados
    'unknown_error_rate': 0.45,  # 45% não categorizados
    'avg_attempts_to_success': 2.8,
}
```

---

## 📋 Plano de Implementação

### **Fase 1: Quick Wins** (1-2 dias)
1. ✅ Expandir patterns em ErrorAnalysis (+20 novos patterns)
2. ✅ Filtrar logs de infra do Docker
3. ✅ Adicionar validação de parênteses/chaves balanceadas

### **Fase 2: Validação** (3-5 dias)
4. ✅ Implementar SyntaxValidator básico
5. ✅ Validadores específicos por linguagem (Node, Java, Ruby)
6. ✅ Integrar com Pipeline (validar antes de executar)

### **Fase 3: Inteligência** (5-7 dias)
7. ✅ HallucinationDetector completo
8. ✅ Cross-reference com ProjectKnowledge
9. ✅ Warnings proativos no prompt

### **Fase 4: Otimização** (contínuo)
10. ✅ Métricas e monitoramento
11. ✅ Cache de padrões
12. ✅ Fine-tuning baseado em dados

---

## 🎯 KPIs de Sucesso

**Antes:**
- ❌ Taxa de erro "desconhecida": ~50%
- ❌ Tentativas até sucesso: 3.5
- ❌ Tempo médio por snapshot: 15min
- ❌ Taxa de alucinação: ~20%

**Meta (Fase 1-2):**
- ✅ Taxa de erro "desconhecida": <15%
- ✅ Tentativas até sucesso: 2.5
- ✅ Tempo médio por snapshot: 10min
- ✅ Taxa de alucinação: <10%

**Meta (Fase 3-4):**
- 🎯 Taxa de erro "desconhecida": <5%
- 🎯 Tentativas até sucesso: 1.8
- 🎯 Tempo médio por snapshot: 7min
- 🎯 Taxa de alucinação: <5%

---

## 🚀 Próximos Passos Imediatos

1. **AGORA:** Expandir patterns de erro (quick win)
2. **HOJE:** Implementar SyntaxValidator básico
3. **AMANHÃ:** Validador Node.js (maior volume de erros)
4. **ESTA SEMANA:** HallucinationDetector MVP

---

## 📊 Dados para Análise

### Repositórios com 100% de falha:
- znsio_teswiz (Java)
- [outros identificados nos logs]

### Erros mais comuns:
1. TypeError: X is not a function (Node.js)
2. Cannot read properties of undefined (Node.js)
3. LoadError: cannot load such file (Ruby)
4. Missing modules/gems

### Oportunidades de melhoria por linguagem:
- **Node.js:** 60% dos erros (maior prioridade)
- **Java:** 25% dos erros
- **Ruby:** 15% dos erros

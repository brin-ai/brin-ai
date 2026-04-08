# Changelog - Melhorias BrinAI

## [Unreleased] - 2026-04-05/06

### Adicionado
- **Sistema de Configuração de Modelos** (`src/core/model_config.py`)
  - Suporte a múltiplos modelos: Small (7b), Medium (14b), Large (30b+), Gemini
  - CLI flags: `--model`, `--model-size`
  - Helper `create_llm()` para instanciação de modelos

- **Sistema de Timeouts Granular** (`src/utils/timeout.py`)
  - Timeout separado para LLM (`--llm-timeout`, default: 300s)
  - Timeout separado para Docker (`--docker-timeout`, default: 600s)
  - Context manager `timeout_context()` multiplataforma

- **Sistema de Permissões** (`src/core/permissions.py`)
  - Correção automática de permissões (chmod) antes do Docker
  - Stage 1 (Host): gradlew, mvnw, *.sh, scripts/*.js, lib/*.js
  - Stage 2 (Container): permissões dentro de containers

- **Métricas de Efetividade** (`src/core/effectiveness.py`, `src/utils/syntax_validators.py`)
  - 3 dimensões: Compilation, Execution, Reproduction
  - Validadores de sintaxe por linguagem (JS/TS, Python, Java, Ruby)
  - Métricas de reprodução com precision/recall/F1

- **ReproductionGrader** (`src/eval/graders/reproduction.py`)
  - Novo grader para sistema de avaliação
  - Compara código gerado com baseline original
  - Threshold: F1 >= 0.5

- **Limpeza de Step Definitions** (`src/utils/step_cleaner.py`)
  - Remove comentários, debug statements, imports não usados
  - Normaliza espaços em branco
  - Suporte a JS/TS, Python, Java, Ruby

### Modificado
- **Pipeline** (`src/core/pipeline.py`)
  - Coleta de métricas em tempo real durante execução
  - Campo `effectiveness` em `pipeline_result`
  - Campo `effectiveness` em cada item de `attempts_log`
  - Integração automática do sistema de permissões

- **Main CLI** (`src/main.py`)
  - Suporte a `--model-size` e múltiplos modelos
  - Timeouts separados (`--llm-timeout`, `--docker-timeout`)
  - Exibe modelo(s) usado(s) no log

- **Eval Runner** (`src/eval_runner.py`)
  - Suporte a timeouts granulares
  - Integração do ReproductionGrader

- **BaseAgent** (`src/agents/base_agent.py`)
  - Suporte a timeout opcional em chamadas LLM
  - Tratamento específico de TimeoutError

### Compatibilidade
- ✅ Todas as mudanças são **retrocompatíveis**
- ✅ Valores padrão reproduzem comportamento anterior
- ✅ Sistema de eval existente continua funcionando
- ✅ Graders anteriores não foram alterados

### Documentação
- Adicionado `IMPLEMENTATION_SUMMARY.md` com detalhes completos
- Docstrings completas em todos os novos módulos
- Exemplos de uso em cada função principal

---

## Como Usar as Novas Funcionalidades

### Multi-modelo
```bash
# Modelo específico
python src/main.py data/sample.jsonl --model qwen2.5-coder:32b

# Todos os modelos small
python src/main.py data/sample.jsonl --model-size small

# Todos os modelos
python src/main.py data/sample.jsonl --model-size all
```

### Timeouts customizados
```bash
python src/main.py data/sample.jsonl \
  --llm-timeout 180 \
  --docker-timeout 900
```

### ReproductionGrader no eval
```bash
# Automaticamente incluído no eval_runner.py
python src/eval_runner.py data/sample.jsonl --output results.json
```

### Limpeza de código
```python
from src.utils.step_cleaner import clean_step_definition

cleaned = clean_step_definition(original_code, language='nodejs')
```

## [2026-04-06] - Gemini Provider Implementation

### Added
- **Gemini Provider completo** (`src/core/gemini_wrapper.py`):
  - Wrapper `ChatGemini` compatível com LangChain BaseChatModel
  - Usa `google-genai>=1.70.0` (mesmo SDK do approach baseline)
  - Suporta modelos: gemini-2.5-flash, gemini-2.5-pro, gemini-2.0-flash, etc.
  - Integração automática com GEMINI_API_KEY do .env
  - Interface consistente com ChatOllama (invoke, test_connection, etc.)

### Changed
- **`requirements.txt`**: Adicionado `google-genai>=1.70.0`
- **`src/core/model_config.py`**: Implementado provider Gemini em `create_llm()`
  - Agora cria instâncias de ChatGemini automaticamente
  - Suporte completo para configuração multi-modelo

### Usage
```bash
# Executar com Gemini
python src/main.py data/sample.jsonl --model gemini-2.5-flash

# Ou usar --model-size (inclui Gemini em small models)
python src/main.py data/sample.jsonl --model-size all
```

### Technical Details
- ChatGemini herda de `BaseChatModel` (LangChain)
- Lazy initialization do cliente Gemini
- Conversão automática de mensagens LangChain para prompts texto
- Logging de tokens (aproximado via contagem de palavras)
- Teste de conexão antes da execução


# Estado Atual do Projeto

> Atualizado em 2026-08-07 a partir do codigo, datasets e artefatos locais deste checkout.
> Use este arquivo junto com [CHANGES.md](./CHANGES.md) como referencia curta do estado corrente.

## Resumo

BrinAI e um sistema multi-agente para gerar *step definitions* BDD/Cucumber a partir de snapshots de repositorios reais. O fluxo atual usa LangGraph para orquestrar planejamento, geracao, execucao e correcao; LangChain agents/ReAct para os agentes LLM; Docker para validar os testes; e metricas Cucumber como fonte autoritativa de sucesso funcional.

## Pipeline Atual

1. `src/main.py` carrega um dataset `.jsonl`/`.json`, resolve a matriz `snapshot x modelo x modo RAG x modo de correcao` e inicializa os agentes.
2. `PlanningAgent` monta o `ExecutionPlan` com feature, scenario, steps, target file, comandos Docker e contexto deterministico do projeto.
3. `LanguageRouter` valida a linguagem pelo arquivo alvo e pelo build file mais proximo, o que evita falso roteamento em monorepos.
4. `UnifiedStepsAgent` gera o arquivo completo para JavaScript/TypeScript, Java ou Ruby, usando tools de grounding do repositorio quando suportadas pelo modelo.
5. O gate local valida sintaxe, linguagem, cobertura de steps, contaminacao de linguagem e outros sinais antes do Docker.
6. Docker executa os comandos do snapshot. O parser Cucumber decide sucesso quando scenarios/steps estao verdes, mesmo que containers auxiliares encerrem depois com codigo nao-zero.
7. `CorrectionAgent` aplica `json_diff`, `search_replace` ou regeneracao completa, com historico de erro, fault localization e reranking de patches.
8. O pipeline preserva a melhor tentativa observavel, registra trajetorias, tool traces, custos LLM e metricas baseline auditaveis.

## Providers e Modelos

- Provider operacional principal: OpenRouter via `langchain-openrouter`.
- Modelo default atual: `openai/gpt-5-mini` quando nenhuma selecao e passada.
- `--model-size small` tambem seleciona `openai/gpt-5-mini`; `medium` e `large` nao possuem modelos ativos neste checkout.
- Modelos Ollama legados (`qwen2.5-coder`, `codellama`, `qwen3`) continuam no registro para selecao explicita e benchmarks por familia.
- Gemini continua suportado via `gemini-2.5-flash` e `src/core/gemini_wrapper.py`, mas nao e o caminho operacional padrao.

## RAG

- RAG e opcional e roda como matriz `rag_off + rag_on` quando `--use-rag` e usado.
- Componentes atuais: `BDDStepChunker`, `EmbeddingGenerator`, `RedisVectorStore`, `HybridBDDRetriever`, `RAGContextBuilder` e `RAGManager`.
- Retrieval atual: hybrid search com pesos semantic 60%, BM25 30% e metadata 10%, mais busca feature-aware e filtro automatico por dominio (`ui`, `api`, `db`, `cli`, `general`).
- Dataset local atual: `data/RAGDataset.jsonl` com 2181 entradas. A populacao do Redis gera chunks BDD-specific a partir dessas entradas.
- Para popular/atualizar o indice: `python scripts/populate_rag.py --dataset data/RAGDataset.jsonl`.

## CLI Atual

```bash
python -B src/main.py data/sample.jsonl
python -B src/main.py data/sample.jsonl --model openai/gpt-5-mini --max-attempts 4
python -B src/main.py data/sample.jsonl --use-rag --rag-populate
python -B src/main.py data/sample.jsonl --generation-samples 3
python -B src/main.py data/sample.jsonl --benchmark-correction
python -B src/main.py data/sample.jsonl --model-family qwen2.5-coder --family-tier all
```

Flags relevantes:

| Flag | Estado atual |
|------|--------------|
| `--model` | seleciona qualquer modelo conhecido ou inferido por nome |
| `--model-size` | usa catalogo ativo; hoje `small`/`all` apontam para `openai/gpt-5-mini` |
| `--model-family` | seleciona familias do registro, incluindo modelos Ollama legados |
| `--benchmark-valid-coder-families` | compara familias coder com small/medium/large completos |
| `--family-tier` | restringe familia para `small`, `medium`, `large` ou `all` |
| `--generation-samples` | best-of-N na geracao, selecionado pelo gate local |
| `--llm-timeout` | timeout de chamadas LLM, default 300s |
| `--docker-timeout` / `--timeout` | timeout Docker, default 600s |
| `--use-rag` | executa `rag_off` e `rag_on` para cada snapshot/modelo |
| `--rag-populate` | popula o Redis antes de executar, requer `--use-rag` |
| `--correction-mode` | `baseline_json_diff` ou `search_replace_first` |
| `--benchmark-correction` | roda comparacao A/B entre estrategias de correcao |

## Artefatos Locais Atuais

- `output/agents_results.json`: resultados completos da rodada local mais recente.
- `output/agents_results_summary.json`: 102 execucoes, 32 sucessos e custo LLM agregado de USD 9.68108635.
- `output/agents_results_metrics.csv`: 102 linhas no formato baseline + extras agenticos.
- `output/agents_results_tool_traces.json`: tool traces agregadas para analise/replay.
- `notebooks/agents_results_metrics_analysis.ipynb`: notebook local de analise das metricas.
- `notebooks/figures/`: figuras geradas pelo notebook; a pasta e ignorada pelo Git.

Resumo do CSV atual:

| Corte | Sucesso funcional |
|-------|-------------------|
| Total | 32/102 (31.4%) |
| `rag_off` | 12/51 (23.5%) |
| `rag_on` | 20/51 (39.2%) |
| Java | 9/26 (34.6%) |
| Node.js | 7/22 (31.8%) |
| Ruby | 16/54 (29.6%) |

## Avaliacao e Metricas

`src/eval/baseline_metrics.py` exporta CSV compativel com o baseline do `gwt-llms-research` e acrescenta campos agenticos:

- custo consolidado por trajetoria e por agente;
- agente/estrategia vencedora;
- modo RAG;
- tool calls e sequencias de tools;
- rubric deterministica com `eval_verdict`;
- sucesso funcional derivado de metricas Cucumber verdes.

Mudanca importante: se o Cucumber reporta scenarios/steps verdes, o pipeline e o CSV nao rebaixam o resultado por sinais estaticos defasados. Isso reduz falsos negativos em runs que passam em runtime, mas cuja extracao estatica de step pattern nao captura toda a normalizacao do framework.

## Testes

O checkout possui 44 arquivos de teste em `tests/`. A cobertura recente adiciona regressao para:

- roteamento de linguagem por build file mais proximo em monorepos;
- cache do `LanguageRouter` escopado por target file;
- summaries Cucumber verdes com encerramento posterior de container auxiliar;
- rejeicao de contagens positivas de `failed` ou `undefined`;
- metricas baseline que promovem sucesso funcional a partir do output Cucumber verde.

## Documentos Historicos

Arquivos `IMPLEMENTATION_*`, alguns diagramas e os textos `BrinAI.md`/`docs/BrinAI  - V2.md` continuam uteis como registro de decisao e material academico. Quando houver divergencia entre esses documentos historicos e o codigo atual, prefira este arquivo, [CHANGES.md](./CHANGES.md), [ARCHITECTURE.md](./ARCHITECTURE.md) e [README.md](../README.md).

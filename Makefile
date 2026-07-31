DATASET ?= data/GivenWhenThenVerifiedLite_30pct_proportional.jsonl
OUTPUT  ?= output/agents_results.json
TRIALS  ?= 1

## --rag-populate
run:
	python3 -B src/main.py $(DATASET) --output $(OUTPUT) --model-size all --llm-timeout 900 --use-rag  --docker-timeout 900 --generation-samples 1

rag:
	python3 -B scripts/populate_rag.py --dataset data/RAGDataset.jsonl

# ─── Avaliação ───────────────────────────────────────────────────────────────



## eval: Roda a suite completa (capability) com 1 trial por task
eval:
	python3 -B src/eval_runner.py $(DATASET) --output $(OUTPUT)

## eval-trials: Roda com múltiplos trials para calcular pass@k  (make eval-trials TRIALS=3)
eval-trials:
	python3 -B src/eval_runner.py $(DATASET) --trials $(TRIALS) --output $(OUTPUT)

## eval-regression: Roda suite de regressão — falha com exit 1 se pass@1 < 80%
eval-regression:
	python3 -B src/eval_runner.py $(DATASET) --suite-type regression --output $(OUTPUT)

## eval-fast: Avaliação rápida sem LLM-grader (não consome chamadas de modelo)
eval-fast:
	python3 -B src/eval_runner.py $(DATASET) --no-llm-grader --output $(OUTPUT)

## eval-dry: Valida o dataset sem executar o pipeline
eval-dry:
	python3 -B src/eval_runner.py $(DATASET) --dry-run

## eval-nodejs: Filtra apenas tasks Node.js
eval-nodejs:
	python3 -B src/eval_runner.py $(DATASET) --filter-lang nodejs --output $(OUTPUT)

## eval-java: Filtra apenas tasks Java
eval-java:
	python3 -B src/eval_runner.py $(DATASET) --filter-lang java --output $(OUTPUT)

tests:
	python3 -m pytest tests -v

## help: Lista todos os targets disponíveis
help:
	@grep -E '^##' Makefile | sed 's/## /  /'


clear:
	find . -type d -name "__pycache__" -exec rm -r {} +

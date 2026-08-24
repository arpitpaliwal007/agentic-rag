.PHONY: help install install-models dev seed demo ask serve ui eval test lint fmt docker-up docker-down clean

PY ?= python3
export PYTHONPATH := src

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:  ## Install runtime dependencies
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

install-models:  ## Install local embedding/reranking models (torch + sentence-transformers)
	$(PY) -m pip install -r requirements-models.txt

dev:  ## Install dev dependencies
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install -e .

seed:  ## Index the bundled demo corpus
	$(PY) -m agentic_rag.cli seed

demo:  ## Full offline demo: no GPU, no model server, no downloads
	LLM_PROVIDER=stub EMBEDDING_PROVIDER=hash RERANK_ENABLED=false $(PY) -m agentic_rag.cli seed
	LLM_PROVIDER=stub EMBEDDING_PROVIDER=hash RERANK_ENABLED=false $(PY) -m agentic_rag.cli ask \
		"What is reciprocal rank fusion and why is it used?"

ask:  ## make ask Q="your question"
	$(PY) -m agentic_rag.cli ask "$(Q)"

serve:  ## Run the FastAPI service on :8080
	$(PY) -m agentic_rag.cli serve --reload

ui:  ## Run the Streamlit UI on :8501
	$(PY) -m agentic_rag.cli ui

eval:  ## Run the golden-set evaluation and write an HTML report
	$(PY) -m agentic_rag.cli eval

eval-fast:  ## Retrieval metrics only (no LLM judge)
	$(PY) -m agentic_rag.cli eval --skip-judge

test:  ## Run the test suite
	$(PY) -m pytest

lint:  ## Lint
	$(PY) -m ruff check src tests

fmt:  ## Auto-fix lint issues
	$(PY) -m ruff check --fix src tests && $(PY) -m ruff format src tests

docker-up:  ## Start api + ui + qdrant
	docker compose up -d --build

docker-down:
	docker compose down

clean:  ## Delete the index and traces
	rm -rf storage/

# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl build-essential \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-models.txt ./
RUN pip install -r requirements.txt

# Optional layer: local embedding + reranking models (CPU torch keeps the image ~1.5 GB
# instead of ~6 GB). Skip with --build-arg WITH_LOCAL_MODELS=false if you serve
# embeddings from vLLM instead.
ARG WITH_LOCAL_MODELS=true
RUN if [ "$WITH_LOCAL_MODELS" = "true" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cpu torch && \
      pip install sentence-transformers ; \
    fi

COPY pyproject.toml ./
COPY src/ ./src/
COPY data/seed/ ./data/seed/
RUN pip install -e . --no-deps

# Bake the embedding model into the image so the first request is not a download.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN if [ "$WITH_LOCAL_MODELS" = "true" ]; then \
      python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')" ; \
    fi

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS http://localhost:8080/health || exit 1

CMD ["uvicorn", "agentic_rag.api.main:app", "--host", "0.0.0.0", "--port", "8080"]

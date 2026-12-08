# vrag: Verification-Driven RAG benchmark, with its own Ollama, in one container.
FROM ollama/ollama:0.40.19 AS ollama

FROM python:3.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    OMP_NUM_THREADS=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    VRAG_OLLAMA_TIMEOUT=1800

RUN apt-get update \
    && apt-get install -y --no-install-recommends socat ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama

WORKDIR /app

# CPU-only torch keeps the image ~2 GB smaller; Ollama does the GPU work, not torch.
RUN pip install --upgrade "pip>=24" && pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
COPY docker/requirements.lock docker/requirements.lock
RUN pip install -r docker/requirements.lock

# Build time is the only time Hugging Face is contacted.
COPY docker/download_models.py docker/download_models.py
RUN python docker/download_models.py
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .
COPY data ./data
COPY pdfs ./pdfs
COPY docker/entrypoint.sh /usr/local/bin/vrag-entrypoint
RUN sed -i 's/\r$//' /usr/local/bin/vrag-entrypoint && chmod +x /usr/local/bin/vrag-entrypoint

EXPOSE 8000
ENTRYPOINT ["vrag-entrypoint"]

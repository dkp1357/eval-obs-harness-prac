# syntax=docker/dockerfile:1.7
# Single multi-target image: api | agent | dashboard
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

RUN pip install --no-cache-dir "uv==0.13.8"

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY demo_agent ./demo_agent
COPY dashboard ./dashboard
COPY config ./config
COPY data ./data
COPY scripts ./scripts

RUN mkdir -p /app/data/runs \
    && useradd --create-home --uid 10001 harness \
    && chown -R harness:harness /app


# ---------------------------------------------------------------- harness API
FROM base AS api
RUN uv sync --frozen --no-dev --extra postgres
USER harness
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status==200 else 1)"
CMD ["uvicorn", "eval_obs_harness.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]


# ----------------------------------------------------------------- demo agent
# Installs the optional agent extra (LangGraph, BM25, sentence-transformers).
FROM base AS agent
RUN uv sync --frozen --no-dev --extra agent
USER harness
EXPOSE 8001
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=2).status==200 else 1)"
CMD ["uvicorn", "demo_agent.app:app", "--host", "0.0.0.0", "--port", "8001"]


# ------------------------------------------------------------------ dashboard
FROM base AS dashboard
RUN uv sync --frozen --no-dev
USER harness
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/', timeout=2).status==200 else 1)"
CMD ["python", "-m", "dashboard.app"]

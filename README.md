# Agentic AI Evaluation & Observability Harness

A framework-agnostic, self-hosted harness for evaluating and observing tool-using AI agents over time.
It consists of four independently runnable pieces in one repository:

1. **Harness API** (`src/eval_obs_harness/`) — FastAPI service that runs datasets of cases against any HTTP agent, enforces RPM/TPM/TPD/context budgets, grades responses, persists results, and emits OTLP telemetry.
2. **Demo agent** (`demo_agent/`) — a dual-domain (`sre` and `techqa`) LangGraph agent exposing the harness HTTP contract. The tool surface per domain is parameterized by `config/profiles.yaml`.
3. **Dashboard** (`dashboard/`) — a NiceGUI front end that talks to the harness API over HTTP: run configurator with live budget bars, run/case drill-down, baseline-vs-candidate comparison, failed-case replay, and Grafana/Tempo deep links.
4. **PLTG stack** (`infra/`, `docker-compose.yml`) — OpenTelemetry Collector fanning one OTLP stream out to Prometheus, Loki, and Tempo, visualized in Grafana. Application code only speaks OTLP; it never imports Prometheus/Loki/Tempo SDKs.

Design choices that shape the repo:

- **Zero paid dependencies out of the box.** The demo agent detects a missing `GROQ_API_KEY` and runs in deterministic extractive fake-LLM mode using a hashing embedder. When `sentence-transformers` is installed it uses real dense embeddings and an optional cross-encoder reranker instead.
- **Telemetry labels stay low-cardinality.** Metric labels are limited to `agent`, `domain`, `model`, `tool_name`, `status`, and `kind`. IDs (`run_id`, `case_id`, `trace_id`) live in logs and span attributes, not metric labels.

## Quickstart

Prerequisites: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), and optionally Docker + Docker Compose.

```bash
uv sync                 # dev deps (pytest, ruff, mypy, langgraph, rank-bm25, datasets, pyarrow)
# optional real embeddings / reranker:
# uv sync --extra agent
```

Run the three local processes in separate terminals:

```bash
uv run demo-agent          # http://localhost:8001  (agent /invoke)
uv run harness-api         # http://localhost:8000  (harness API)
uv run harness-dashboard   # http://localhost:8080  (NiceGUI dashboard)
```

Without a `GROQ_API_KEY`, the demo agent logs a warning and uses the deterministic fake LLM path automatically. Open the dashboard at http://localhost:8080, pick a golden dataset, start a run, and open the run detail page.

For the full observability stack:

```bash
docker compose up --build
```

| Service | URL | Notes |
| --- | --- | --- |
| Dashboard | http://localhost:8080 | calls `harness-api` via `HARNESS_API_URL` |
| Harness API | http://localhost:8000 | `/docs` for OpenAPI |
| Demo agent | http://localhost:8001 | `/health`, `/profiles`, `/tools`, `/invoke` |
| Grafana | http://localhost:3000 | anonymous admin, datasources pre-provisioned |
| Prometheus | http://localhost:9090 | scrapes collector `:8889` |
| Tempo | http://localhost:3200 | OTLP traces |
| Loki | http://localhost:3100 | OTLP logs |
| Collector | localhost:4317 / 4318 | OTLP gRPC / HTTP |

Postgres is available behind a compose profile. The API image includes `asyncpg`:

```bash
HARNESS_DATABASE_URL=postgresql+asyncpg://harness:harness@postgres:5432/harness \
  docker compose --profile postgres up --build
```

Keep the harness API at **one worker**. Run state (in-flight tasks, pause/cancel events, live budget buckets) is in-process; SQLite/Postgres provides durability and resumability, not multi-worker coordination.

## Harness API

All endpoints are served by `eval_obs_harness.api:app`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | service, DB, telemetry status |
| `POST` | `/runs` | multipart: `file` (`.jsonl`/`.csv`), `agent_endpoint`, `name`, `budget` (JSON form field), `eval_config` (JSON form field), `autostart` |
| `GET` | `/runs` | recent runs with progress/pass rate/token usage |
| `GET` | `/runs/{run_id}` | run summary |
| `GET` | `/runs/{run_id}/cases` | per-case results, optional `?status=` filter |
| `GET` | `/runs/{run_id}/cases/{case_id}` | one case with grades, tool calls, contexts |
| `GET` | `/runs/{run_id}/budget` | live (or last persisted) budget snapshot |
| `POST` | `/runs/{run_id}/pause` | stop scheduling new cases; in-flight case finishes |
| `POST` | `/runs/{run_id}/resume` | resume a paused run, or start a queued (`autostart=false`) run |
| `POST` | `/runs/{run_id}/cancel` | cancel run, leaving unstarted cases pending |
| `POST` | `/runs/{run_id}/replay-failed` | new run containing only `failed`, `error`, and `context_overflow` cases |
| `GET` | `/compare?baseline=...&candidate=...` | metric comparison table (pass rate, tool accuracy, judge, semantic, latency, tokens, context utilization) |
| `GET` | `/golden-datasets` | list committed `golden_*.jsonl` files in `HARNESS_DATA_DIR` |
| `GET` | `/golden-datasets/{name}` | download a golden dataset (strict filename validation) |

A created run snapshots the submitted dataset to `data/runs/<run_id>/dataset.jsonl` and persists per-case state, so a paused or interrupted run resumes only pending cases.

### Agent contract

Any HTTP service can be evaluated. The harness sends `POST <agent_endpoint>` with JSON:

```json
{"run_id": "run_…", "case_id": "…", "domain": "techqa", "input": "…"}
```

It also propagates W3C trace context via `traceparent` (plus `x-harness-run-id`). The agent returns:

```json
{
  "output": "final answer",
  "tool_calls": [{"name": "search_kb", "args": {"query": "…", "domain": "techqa"}}],
  "retrieved_contexts": ["[doc-id] text …"],
  "citations": ["doc-id"],
  "usage": {"input_tokens": 123, "output_tokens": 45}
}
```

`4xx/5xx` responses mark the case `error`. `429` responses are retried honoring `Retry-After` with exponential backoff plus jitter, up to `HARNESS_MAX_429_RETRIES`.

### Budget semantics

`RunBudgetConfig` defaults: `max_rpm=30`, `max_tpm=6000`, `max_tpd=100000`, `max_context_tokens=8192`, `max_concurrency=2`, `on_budget_exceeded="pause"`.

- **RPM/TPM** are dual token buckets (capacity = limit, refill = limit/60 per second). Acquiring waits when depleted and records wait time in telemetry.
- **Concurrency** is bounded by a semaphore.
- **Context overflow** is checked before any agent call: `estimate_tokens(input) > max_context_tokens` marks the case `context_overflow` without invoking the agent.
- **TPD** reserves `estimate_tokens(input) + 512` before the call and reconciles to actual response usage afterwards; remaining TPD persists across pauses.
- **`on_budget_exceeded`**:
  - `pause` — run becomes `paused` with a reason; resume later.
  - `fail_fast` — running case is marked `error`, run becomes `failed`, remaining cases stay pending.
  - `skip` — the case is marked `skipped` and the run continues.

Judge-model tokens are excluded from the agent's budget accounting.

### Graders (`EvalConfig.graders`)

| Grader | Behavior |
| --- | --- |
| `tool_selection` | `expected_tool` appears in returned tool calls |
| `tool_args` | expected args subset (`subset` default) or `exact` match |
| `output_accuracy` | `contains` / `exact` / `token_f1` (threshold `0.3` default) |
| `refusal` | refusal detected (or empty output) when `expect_refusal=true` |
| `citation_grounding` | at least half of returned citations appear in retrieved contexts |
| `semantic_similarity` | cosine similarity using sentence-transformers when available, hashing embedder fallback (threshold `0.5`) |
| `judge` | optional LLM-as-a-Judge (disabled unless `enable_judge=true` and a judge key/model is configured) |

A whole case passes only when every applicable grade passes. `metadata.match_mode` (`contains`, `exact`, `token_f1`) overrides the global output match mode for a case and selects whether semantic similarity applies. Judge verdicts produce faithfulness/relevance/groundedness scores and a critique.

### Telemetry

Set `OTEL_EXPORTER_OTLP_ENDPOINT` to export; when unset, spans/metrics exist locally but are not exported. `OTEL_EXPORTER_OTLP_PROTOCOL` selects the transport: `http/protobuf` (default, e.g. `http://localhost:4318`) or `grpc` (e.g. `http://localhost:4317`).

- **Traces**: `eval.case` → `agent_invoke` → agent `agent_request` → `tool_call` / `bm25_search` / `embed_query` / `rrf_merge` / `rerank`. `traceparent` is injected by the harness and continued by the demo agent (the agent's runs carry `trace_id`, shown as a Grafana/Tempo deep link in the dashboard).
- **Metrics**: `eval_tokens_consumed_total`, `eval_rate_limit_wait_seconds`, `eval_429_retries_total`, `eval_context_overflow_total`, `agent_steps_per_task`, `tool_calls_total`, `tool_call_error_rate`, `eval_case_duration_seconds`, `eval_pass_rate`, `eval_context_utilization`. Labels are low-cardinality only (`agent`, `domain`, `model`, `tool_name`, `status`, `kind`).
- **Logs**: structured JSON emitted through OTel logs to Loki, correlated to traces via trace context.

Collector pipelines: metrics → Prometheus scrape (`:8889`), logs → Loki, traces → Tempo. Grafana provisioning includes a `Harness Overview` dashboard and Prometheus/Loki/Tempo datasources with trace↔log correlation. In the compose stack, Grafana links point at `http://localhost:3000` (`HARNESS_GRAFANA_URL`).

## Datasets & golden files

Datasets are JSONL or CSV. Required fields: `id`, `input`. Optional fields: `domain` (default `generic`), `expected_tool`, `expected_args`, `reference_context`, `expected_output`, `expect_refusal`, `metadata`. CSV cells for `expected_args`/`metadata` are JSON; `expect_refusal` accepts `true/false/1/0`.

Committed golden datasets:

- `data/golden_techqa.jsonl` — 15 cases: 10 answerable + 5 impossible, sourced from `nvidia-techqa-rag-eval.parquet`. Answerable cases expect `search_kb`; impossible cases expect refusal.
- `data/golden_sre.jsonl` — 15 cases: 4 sampled from Hugging Face `miyad316/sre-agentic-trajectories-devops` plus 11 authored cases (6 answerable exercising `fetch_service_logs`/`check_deploy_status` and 5 refusal decoys). HF-derived cases intentionally leave `expected_tool` unset because their source tool names (`k8s_*`, `linux_*`) do not map to the demo agent's tool surface; they are graded on answer quality only.
- Manifests: `data/golden_techqa.manifest.json`, `data/golden_sre.manifest.json` record seed 42, selected IDs, and selection counts.
- Demo KB: `data/kb/techqa/` (496 generated markdown docs) and `data/kb/sre/` (8 runbooks); SRE service/log/deploy fixtures live in `data/fixtures/sre/services.yaml`.

Regenerate deterministically (selection is sorted + seeded; output is byte-identical):

```bash
uv run python scripts/build_datasets.py   # needs local parquet + Hugging Face network
uv run eval-obs-harness validate          # validates committed golden JSONL files
```

The source parquet is gitignored and not shipped in the Docker build; committed KB/golden files are. The golden tests skip parquet regeneration when the local source is absent and otherwise compare regenerated bytes against the committed files.

## Demo agent

- Profiles in `config/profiles.yaml`: `sre` exposes `search_kb`, `fetch_service_logs`, `check_deploy_status`; `techqa` exposes `search_kb` only.
- RAG: front-matter-aware markdown chunking (~350 words, 15% heading-aware overlap, metadata `doc_id/domain/section/source`), domain pre-filter, BM25 + dense fusion via weighted RRF (BM25 1.0, dense 0.5) with document-level aggregation, optional cross-encoder rerank via `DEMO_AGENT_USE_RERANK=1`, citations enforced.
- Loop: LangGraph `plan → tools → generate → validate` with one citation-repair retry; falls back to an equivalent sequential loop if LangGraph is unavailable.
- Fake-LLM mode (`DEMO_AGENT_FAKE_LLM=1` or no `GROQ_API_KEY`): rule-based planning, deterministic `HashingEmbedder` (crc32 feature hashing), extractive answers from retrieved chunks/tool outputs, and refusal when evidence coverage is weak.
- LLM mode: OpenAI-compatible chat completions (`GROQ_API_KEY`, `DEMO_AGENT_LLM_BASE_URL`, `DEMO_AGENT_LLM_MODEL`).

### Baseline in no-key mode

With the deterministic extractive path (no `GROQ_API_KEY`, hashing embedder), the committed goldens are a modest baseline, not a tuned SOTA result:

- **TechQA**: 4/15 pass. Tool selection/args 10/10; refusal 0/5; output accuracy 4/10; citation grounding 8/10; semantic 4/10. Retrieval misses and extractive answer selection limit answer quality.
- **SRE**: 11/15 pass. Authored answerable cases 6/6 and refusals 5/5 pass; the 4 HF-derived incidents expect environment-specific telemetry diagnoses whose facts are not in the demo KB, so the extractive agent refuses or misses them.

This is the intended "no paid dependencies" baseline; tests assert behavior, not a high pass rate. Configure a real LLM key and/or install the `agent` extra with `sentence-transformers` for stronger results.

## Dashboard

NiceGUI app at `/` (configurator + run list) and `/compare` (baseline vs candidate table), with `/runs/{run_id}` drill-down:

- Select a golden dataset or upload `.jsonl`/`.csv`.
- Set budgets, overflow policy, semantic grader, and optional judge model.
- Run detail auto-refreshes: pass rate, cases, tokens, live RPM/TPM/TPD bars.
- Pause / resume / cancel controls; replay failed cases as a new run.
- Per-case grades, tool calls, citations, retrieved contexts, errors, judge critique, and a Tempo deep link to the trace in Grafana.

The dashboard only calls the harness API over HTTP (`HARNESS_API_URL`); it never imports runner/persistence internals. Other env vars: `GRAFANA_URL`, `TEMPO_DATASOURCE_UID`, `DEMO_AGENT_URL`.

## Configuration reference

Harness (`HARNESS_*` env vars or `.env`):

| Variable | Default |
| --- | --- |
| `HARNESS_DATABASE_URL` | `sqlite+aiosqlite:///./data/harness.db` |
| `HARNESS_DATA_DIR` | `data` |
| `HARNESS_AGENT_TIMEOUT_SECONDS` | `120` |
| `HARNESS_MAX_429_RETRIES` | `5` |
| `HARNESS_RETRY_BASE_SECONDS` / `HARNESS_RETRY_MAX_SECONDS` | `0.5` / `20` |
| `HARNESS_DEFAULT_AGENT_ENDPOINT` | `http://localhost:8001/invoke` |
| `HARNESS_GRAFANA_URL` | `http://localhost:3000` |
| `HARNESS_TEMPO_DATASOURCE_UID` | `tempo` |
| `HARNESS_LLM_API_KEY` (fallback `GROQ_API_KEY`) | unset |
| `HARNESS_LLM_BASE_URL` / `HARNESS_LLM_MODEL` | Groq API / `llama-3.3-70b-versatile` |
| `HARNESS_JUDGE_MODEL` | falls back to LLM model |
| `HARNESS_LLM_TIMEOUT_SECONDS` | `45` |
| `HARNESS_CORS_ORIGINS` | `["*"]` |

Demo agent: `DEMO_AGENT_KB_DIR`, `DEMO_AGENT_FIXTURES`, `DEMO_AGENT_PROFILES`, `DEMO_AGENT_FAKE_LLM`, `GROQ_API_KEY`, `DEMO_AGENT_LLM_BASE_URL`, `DEMO_AGENT_LLM_MODEL`, `DEMO_AGENT_USE_DENSE`, `DEMO_AGENT_USE_RERANK`.

OpenTelemetry: `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME`, `DEPLOY_ENV`.

## Development & quality gates

```bash
uv run pytest -q
uv run ruff check .
uv run mypy src demo_agent dashboard
uv run eval-obs-harness validate
docker compose config -q
```

Tests cover contracts, dataset parsing/validation, token buckets/budget accounting, graders (deterministic + semantic + judge), telemetry label cardinality and trace continuation, the demo agent RAG/refusal/trace behavior, golden dataset determinism, and API/runner integration against live local test agents (submit, grade, pause/resume/cancel, replay, compare, context overflow, 429 retries, budget policies, validation errors).

## Repository layout

```text
src/eval_obs_harness/   contracts, config, db, dataset, budget, telemetry, llm, grading, store, runner, api, cli
demo_agent/             FastAPI agent, LangGraph loop, hybrid RAG, tools, profiles, settings
dashboard/              NiceGUI dashboard
config/profiles.yaml    sre / techqa tool profiles
data/                   committed golden datasets/manifests + KB; ignored runtime runs/
infra/                  collector, prometheus, loki, tempo, grafana provisioning/dashboard
scripts/                deterministic dataset/KB builder
tests/                  pytest suite + live test-agent fixtures
Dockerfile              multi-target image: api | agent | dashboard
docker-compose.yml      PLTG stack + services + optional postgres profile
```

## Known scope boundaries

- No GitHub Actions/CI workflow is included yet (deliberately deferred).
- CI-style multi-worker harness deployment is out of scope for the in-process manager; use one API worker.
- Golden datasets are small evaluation slices (15 cases each: 10 answerable + 5 refusal/impossible), intended for harness/observability demonstration rather than benchmark claims.

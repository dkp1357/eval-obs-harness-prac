"""FastAPI service exposing the demo agent over the harness HTTP contract."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from eval_obs_harness.contracts import AgentRequest, AgentResponse
from eval_obs_harness.llm import LLMClient
from eval_obs_harness.telemetry import Telemetry, setup_telemetry

from .graph import DemoAgent
from .profiles import load_profiles
from .rag import HybridRetriever, load_kb
from .settings import AgentSettings
from .tools import TOOL_SPECS, ToolRuntime, load_services

LOG = logging.getLogger(__name__)


def create_app(
    *,
    settings: AgentSettings | None = None,
    telemetry: Telemetry | None = None,
    agent: DemoAgent | None = None,
) -> FastAPI:
    cfg = settings or AgentSettings()
    telemetry = telemetry or setup_telemetry(cfg.service_name)

    if agent is None:
        chunks = load_kb(cfg.kb_dir)
        retriever = HybridRetriever(
            chunks,
            dense=cfg.use_dense,
            dense_model=cfg.dense_model,
            rerank=cfg.use_rerank,
            rerank_model=cfg.rerank_model,
            telemetry=telemetry,
        )
        runtime = ToolRuntime(retriever, load_services(cfg.fixtures_path), telemetry)
        profiles = load_profiles(cfg.profiles_path)
        llm = LLMClient(
            cfg.llm_base_url, cfg.llm_api_key, cfg.llm_model, cfg.llm_timeout_seconds
        )
        agent = DemoAgent(
            retriever=retriever,
            runtime=runtime,
            profiles=profiles,
            llm=llm,
            telemetry=telemetry,
            fake_llm=bool(cfg.fake_llm),
            default_top_k=cfg.default_top_k,
        )
        LOG.info(
            "demo agent ready",
            extra={
                "event": "agent_ready",
                "detail": f"chunks={len(chunks)} fake_llm={cfg.fake_llm}",
            },
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield

    app = FastAPI(title="Demo Agent (sre + techqa)", version="0.1.0", lifespan=lifespan)
    app.state.agent = agent
    app.state.settings = cfg
    app.state.telemetry = telemetry

    @app.get("/health")
    async def health() -> dict[str, object]:
        retriever = agent.retriever
        return {
            "status": "ok",
            "chunks": len(retriever.chunks),
            "domains": retriever.domains,
            "profiles": sorted(agent.profiles.profiles),
            "fake_llm": agent.fake_llm,
            "dense": retriever.dense_enabled,
            "rerank": retriever.rerank_enabled,
        }

    @app.get("/profiles")
    async def list_profiles() -> dict[str, object]:
        return {
            "default_profile": agent.profiles.default_profile,
            "profiles": {
                name: profile.model_dump() for name, profile in agent.profiles.profiles.items()
            },
        }

    @app.get("/tools")
    async def tools() -> dict[str, object]:
        return {name: spec.model_dump() for name, spec in TOOL_SPECS.items()}

    async def _handle(payload: AgentRequest, request: Request) -> AgentResponse:
        headers = {key.lower(): value for key, value in request.headers.items()}
        with telemetry.use_remote_context(headers), telemetry.span(
            "agent_request",
            {"agent.profile": payload.domain, "case_id": payload.case_id},
        ) as span:
            response = await agent.run(payload)
            span.set_attribute("agent.tool_calls", len(response.tool_calls))
            span.set_attribute("agent.tokens", response.usage.total_tokens)
            LOG.info(
                "agent answered",
                extra={
                    "run_id": payload.run_id,
                    "case_id": payload.case_id,
                    "domain": payload.domain,
                    "trace_id": telemetry.current_trace_id(),
                    "event": "agent_answer",
                },
            )
            return response

    @app.post("/invoke", response_model=AgentResponse)
    async def invoke(payload: AgentRequest, request: Request) -> AgentResponse:
        return await _handle(payload, request)

    @app.post("/", response_model=AgentResponse)
    async def invoke_root(payload: AgentRequest, request: Request) -> AgentResponse:
        return await _handle(payload, request)

    @app.exception_handler(KeyError)
    async def key_error_handler(request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    return app


app = create_app()


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run("demo_agent.app:app", host="0.0.0.0", port=8001, log_config=None)

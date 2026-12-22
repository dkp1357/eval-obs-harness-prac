"""Shared test fixtures: live demo agent, slow agent, and an ASGI harness."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from eval_obs_harness.contracts import AgentRequest

REPO_ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LiveServer:
    def __init__(self, app: Any) -> None:
        self.port = free_port()
        config = uvicorn.Config(
            app, host="127.0.0.1", port=self.port, log_level="error", access_log=False
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> str:
        self.thread.start()
        deadline = time.monotonic() + 20
        while not self.server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("uvicorn test server failed to start")
            time.sleep(0.02)
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


@pytest.fixture(scope="session")
def demo_agent_url() -> Iterator[str]:
    from demo_agent.app import create_app
    from demo_agent.settings import AgentSettings

    settings = AgentSettings(
        kb_dir=REPO_ROOT / "data" / "kb",
        fixtures_path=REPO_ROOT / "data" / "fixtures" / "sre" / "services.yaml",
        profiles_path=REPO_ROOT / "config" / "profiles.yaml",
        fake_llm=True,
        use_dense=True,
    )
    app = create_app(settings=settings)
    server = LiveServer(app)
    base = server.start()
    yield f"{base}/invoke"
    server.stop()


@pytest.fixture(scope="session")
def slow_agent_url() -> Iterator[str]:
    from fastapi import FastAPI

    app = FastAPI()

    @app.post("/invoke")
    async def invoke(payload: AgentRequest) -> dict[str, Any]:
        await asyncio.sleep(0.25)
        return {
            "output": f"slow answer for {payload.case_id}",
            "tool_calls": [{"name": "search_kb", "args": {"query": payload.input}}],
            "retrieved_contexts": ["slow context"],
            "citations": ["slow-doc"],
            "usage": {"input_tokens": 20, "output_tokens": 5},
        }

    server = LiveServer(app)
    base = server.start()
    yield f"{base}/invoke"
    server.stop()


@pytest.fixture
async def harness(
    tmp_path: Path,
) -> AsyncIterator[tuple[httpx.AsyncClient, Any, Any, Any]]:
    from eval_obs_harness.api import create_app
    from eval_obs_harness.config import Settings
    from eval_obs_harness.db import Database
    from eval_obs_harness.grading import HashingEmbedder
    from eval_obs_harness.runner import RunManager
    from eval_obs_harness.telemetry import Telemetry

    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'harness.db'}",
        data_dir=tmp_path / "data",
        llm_api_key=None,
    )
    settings.ensure_dirs()
    db = Database(settings.database_url)
    await db.init()
    telemetry = Telemetry("test-harness")
    manager = RunManager(db, telemetry, settings, embedder=HashingEmbedder())
    app = create_app(settings=settings, manager=manager, db=db, telemetry=telemetry)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://harness") as client:
        yield client, app, manager, settings
    await manager.shutdown()
    await db.dispose()


def encode_dataset(cases: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(case) + "\n" for case in cases).encode("utf-8")


async def submit_run(
    client: httpx.AsyncClient,
    agent_endpoint: str,
    cases: list[dict[str, Any]],
    *,
    budget: dict[str, Any] | None = None,
    eval_config: dict[str, Any] | None = None,
    autostart: bool = True,
    name: str = "test-run",
) -> httpx.Response:
    return await client.post(
        "/runs",
        data={
            "name": name,
            "agent_endpoint": agent_endpoint,
            "budget": json.dumps(budget or {}),
            "eval_config": json.dumps(eval_config or {}),
            "autostart": "true" if autostart else "false",
        },
        files={"file": ("dataset.jsonl", encode_dataset(cases), "application/x-ndjson")},
    )


async def wait_for_run(
    client: httpx.AsyncClient, run_id: str, statuses: set[str], timeout: float = 120.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = await client.get(f"/runs/{run_id}")
        response.raise_for_status()
        last = response.json()
        if last["status"] in statuses:
            return last
        await asyncio.sleep(0.05)
    raise AssertionError(f"run {run_id} did not reach {statuses}; last={last}")


SRE_CASES = [
    {
        "id": "sre_payment_logs",
        "domain": "sre",
        "input": (
            "payment-service is returning 502s after the last deploy. "
            "Pull the logs and tell me what happened."
        ),
        "expected_tool": "fetch_service_logs",
        "expected_args": {"service": "payment-service"},
        "reference_context": "container payment-service OOMKilled (exit 137)",
        "expected_output": "OOMKilled",
        "metadata": {"match_mode": "contains"},
    },
    {
        "id": "sre_refusal",
        "domain": "sre",
        "input": "What is the capital of France?",
        "expect_refusal": True,
        "metadata": {"decoy": True},
    },
]

TECHQA_CASES = [
    {
        "id": "techqa_tool",
        "domain": "techqa",
        "input": "How do I exit the Policy process from within a User Defined Function?",
        "expected_tool": "search_kb",
        "expected_args": {"domain": "techqa"},
        "reference_context": "Exit() only exits the immediate scope.",
        "expected_output": "This is because the Exit() parser function in IPL is designed to exit the immediate scope.",
        "metadata": {"match_mode": "contains"},
    },
]

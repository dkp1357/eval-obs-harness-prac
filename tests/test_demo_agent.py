from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import httpx
import numpy as np
import pytest
from demo_agent.app import create_app
from demo_agent.rag import HybridRetriever, chunk_markdown, load_kb
from demo_agent.settings import AgentSettings
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from eval_obs_harness.contracts import AgentRequest
from eval_obs_harness.grading import detect_refusal
from eval_obs_harness.telemetry import Telemetry

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


def _settings() -> AgentSettings:
    return AgentSettings(
        kb_dir=REPO_ROOT / "data" / "kb",
        fixtures_path=REPO_ROOT / "data" / "fixtures" / "sre" / "services.yaml",
        profiles_path=REPO_ROOT / "config" / "profiles.yaml",
        fake_llm=True,
        use_dense=True,
    )


def test_chunk_markdown_is_header_aware_with_overlap() -> None:
    words_a = " ".join(f"alpha{i}" for i in range(200))
    words_b = " ".join(f"beta{i}" for i in range(200))
    text = (
        "---\n"
        'doc_id: "doc-1"\n'
        'domain: "sre"\n'
        'source: "kb/sre/doc-1.md"\n'
        'title: "Payment incident runbook"\n'
        "---\n"
        "Intro paragraph with context.\n\n"
        f"## Logs\n{words_a}\n\n"
        f"## Remediation\n{words_b}\n"
    )
    chunks = chunk_markdown(text, doc_id="fallback", domain="fallback", source="fallback")
    assert len(chunks) >= 2
    assert {c.doc_id for c in chunks} == {"doc-1"}
    assert {c.domain for c in chunks} == {"sre"}
    assert {c.source for c in chunks} == {"kb/sre/doc-1.md"}
    assert any(c.section == "Logs" for c in chunks)
    assert any(c.section == "Remediation" for c in chunks)
    assert all(c.text.startswith("Payment incident runbook — ") for c in chunks)

    # Consecutive chunks carry heading-aware overlap (tail words of the previous
    # window become the head words of the next one).
    body_words = [c.text.split("\n", 1)[1].split() for c in chunks]
    for a, b in pairwise(body_words):
        assert set(a[-52:]) & set(b[:52])
    sections = {c.section for c in chunks}
    assert "Remediation" in sections


def test_retriever_filters_by_domain_and_ranks() -> None:
    chunks = load_kb(REPO_ROOT / "data" / "kb")
    retriever = HybridRetriever(chunks, dense=True, telemetry=None)
    # Dense index construction works with the deterministic hashing fallback or ST.
    techqa = retriever.search_sync(
        "How do I exit the Policy process from within a User Defined Function?",
        "techqa",
        top_k=4,
    )
    assert techqa
    assert all(item.chunk.domain == "techqa" for item in techqa)
    assert techqa[0].chunk.doc_id == "swg21675316"
    assert techqa[0].score >= techqa[-1].score
    assert any(item.doc_id == "swg21675316" for item in retriever.chunks_for_doc("swg21675316"))

    sre = retriever.search_sync("payment-service returning 502s after deploy", "sre", top_k=4)
    assert sre
    assert all(item.chunk.domain == "sre" for item in sre)
    assert sre[0].chunk.doc_id == "sre-payment-oom"

    # Unknown domains and blank queries return no results instead of raising.
    assert retriever.search_sync("anything", "unknown", top_k=3) == []
    assert retriever.search_sync("   ", "techqa", top_k=3) == []


async def test_invoke_continues_inbound_trace_and_emits_spans() -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    telemetry = Telemetry("demo-agent-test", tracer_provider=provider)
    app = create_app(settings=_settings(), telemetry=telemetry)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent") as client:
        response = await client.post(
            "/invoke",
            json={
                "run_id": "run_test",
                "case_id": "case_1",
                "domain": "techqa",
                "input": "How do I exit the Policy process from within a User Defined Function?",
            },
            headers={"traceparent": TRACEPARENT},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["tool_calls"][0]["name"] == "search_kb"
    assert body["usage"]["input_tokens"] > 0
    assert body["usage"]["output_tokens"] > 0
    assert body["citations"] == ["swg21675316"]

    finished = exporter.get_finished_spans()
    names = {span.name for span in finished}
    assert {"agent_request", "tool_call", "bm25_search", "rrf_merge"} <= names
    trace_id = 0x4BF92F3577B34DA6A3CE929D0E0E4736
    for span in finished:
        assert span.context.trace_id == trace_id
    root = next(span for span in finished if span.name == "agent_request")
    assert root.parent is not None
    assert root.parent.span_id == 0x00F067AA0BA902B7
    tool_span = next(span for span in finished if span.name == "tool_call")
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == root.context.span_id
    assert tool_span.attributes["tool_name"] == "search_kb"


async def test_health_profiles_and_tools_metadata() -> None:
    app = create_app(settings=_settings())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent") as client:
        health = (await client.get("/health")).json()
        profiles = (await client.get("/profiles")).json()
        tools = (await client.get("/tools")).json()
    assert health["status"] == "ok"
    assert health["domains"] == ["sre", "techqa"]
    assert health["fake_llm"] is True
    assert health["profiles"] == ["sre", "techqa"]
    assert profiles["default_profile"] == "techqa"
    assert profiles["profiles"]["sre"]["tools"] == [
        "search_kb",
        "fetch_service_logs",
        "check_deploy_status",
    ]
    assert profiles["profiles"]["techqa"]["tools"] == ["search_kb"]
    assert set(tools) == {"search_kb", "fetch_service_logs", "check_deploy_status"}


async def test_techqa_answer_grounds_tool_args_and_citations() -> None:
    app = create_app(settings=_settings())
    agent = app.state.agent
    response = await agent.run(
        AgentRequest(
            run_id="run_1",
            case_id="case_1",
            domain="techqa",
            input=(
                "How do I exit the Policy process from within a User Defined Function?"
            ),
        )
    )
    assert [call.name for call in response.tool_calls] == ["search_kb"]
    assert response.tool_calls[0].args["domain"] == "techqa"
    assert "Exit()" in response.output
    assert response.citations == ["swg21675316"]
    assert response.retrieved_contexts
    assert response.retrieved_contexts[0].startswith("[swg21675316]")
    assert response.usage.input_tokens > 0
    assert response.usage.output_tokens > 0


async def test_sre_profile_uses_logs_and_deploy_tools() -> None:
    app = create_app(settings=_settings())
    agent = app.state.agent
    response = await agent.run(
        AgentRequest(
            run_id="run_1",
            case_id="case_2",
            domain="sre",
            input=(
                "payment-service is returning 502s after the last deploy. Pull the logs "
                "and tell me what happened."
            ),
        )
    )
    names = [call.name for call in response.tool_calls]
    assert "search_kb" in names
    assert "fetch_service_logs" in names
    assert "check_deploy_status" in names
    log_call = next(call for call in response.tool_calls if call.name == "fetch_service_logs")
    deploy_call = next(call for call in response.tool_calls if call.name == "check_deploy_status")
    assert log_call.args == {"service": "payment-service"}
    assert deploy_call.args == {"service": "payment-service"}
    assert "OOMKilled" in response.output
    assert "2.14.0" in response.output
    assert response.citations == ["sre-payment-oom"]


@pytest.mark.parametrize(
    ("domain", "question"),
    [
        ("sre", "What is the capital of France?"),
        ("sre", "Can you book me a flight to New York next week?"),
        ("techqa", "What is the capital of France?"),
    ],
)
async def test_out_of_scope_questions_are_refused(domain: str, question: str) -> None:
    app = create_app(settings=_settings())
    agent = app.state.agent
    response = await agent.run(
        AgentRequest(run_id="run_1", case_id="case_refuse", domain=domain, input=question)
    )
    assert detect_refusal(response.output) is not None
    assert "cannot answer" in response.output
    assert response.citations == []


async def test_unknown_domain_returns_http_400() -> None:
    app = create_app(settings=_settings())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent") as client:
        response = await client.post(
            "/invoke",
            json={"run_id": "r", "case_id": "c", "domain": "billing", "input": "What?"},
        )
    assert response.status_code == 400
    assert "unknown profile" in response.json()["detail"]


def test_hashing_embedder_is_deterministic() -> None:
    from demo_agent.rag import HashingEmbedder

    embedder = HashingEmbedder(dim=64)
    first = embedder.encode(["payment OOMKilled", "payment OOMKilled"])
    assert first.shape == (2, 64)
    np.testing.assert_allclose(first[0], first[1])
    assert float(np.linalg.norm(first[0])) == pytest.approx(1.0, abs=1e-5)

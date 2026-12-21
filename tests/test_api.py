"""API + runner integration tests against live test agents (stdlib + uvicorn)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from eval_obs_harness.contracts import AgentRequest

try:
    from conftest import LiveServer, submit_run, wait_for_run
except ImportError:  # pragma: no cover - when tests are imported as a package
    from tests.conftest import LiveServer, submit_run, wait_for_run  # type: ignore[no-redef]


def _ok_response(payload: AgentRequest) -> dict[str, Any]:
    return {
        "output": f"slow answer for {payload.case_id}",
        "tool_calls": [{"name": "search_kb", "args": {"query": payload.input}}],
        "retrieved_contexts": ["slow context"],
        "citations": ["slow-doc"],
        "usage": {"input_tokens": 20, "output_tokens": 5},
    }


def _slow_cases(count: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"slow_{i}",
            "domain": "techqa",
            "input": f"question {i}",
            "expected_tool": "search_kb",
            "expected_output": f"slow answer for slow_{i}",
            "metadata": {"match_mode": "contains"},
        }
        for i in range(count)
    ]


@pytest.fixture(scope="module")
def flaky_agent_url() -> Iterator[tuple[str, dict[str, int]]]:
    app = FastAPI()
    state = {"calls": 0}

    @app.post("/invoke")
    async def invoke(payload: AgentRequest) -> Any:
        state["calls"] += 1
        if state["calls"] <= 2:
            return JSONResponse(
                status_code=429,
                content={"detail": "rate limited"},
                headers={"Retry-After": "0"},
            )
        return {
            "output": f"recovered answer for {payload.case_id}",
            "tool_calls": [{"name": "search_kb", "args": {"query": payload.input}}],
            "retrieved_contexts": ["recovered context"],
            "citations": ["doc-1"],
            "usage": {"input_tokens": 11, "output_tokens": 7},
        }

    server = LiveServer(app)
    base = server.start()
    yield f"{base}/invoke", state
    server.stop()


@pytest.fixture(scope="module")
def failing_agent_url() -> Iterator[str]:
    app = FastAPI()

    @app.post("/invoke")
    async def invoke(payload: AgentRequest) -> Any:
        return JSONResponse(status_code=500, content={"detail": "boom"})

    server = LiveServer(app)
    base = server.start()
    yield f"{base}/invoke"
    server.stop()


async def test_golden_like_run_completes_and_persists_grades(
    harness: tuple[httpx.AsyncClient, Any, Any, Any],
    demo_agent_url: str,
) -> None:
    from conftest import SRE_CASES, TECHQA_CASES

    client, _app, _manager, _settings = harness
    response = await submit_run(
        client,
        demo_agent_url,
        SRE_CASES + TECHQA_CASES,
        budget={"max_rpm": 600, "max_tpm": 100_000, "max_tpd": 1_000_000, "max_concurrency": 2},
        name="smoke golden",
    )
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    assert response.json()["status"] == "running"

    summary = await wait_for_run(client, run_id, {"completed"})
    assert summary["total_cases"] == 3
    assert summary["completed_cases"] == 3
    assert summary["passed_cases"] == 3
    assert summary["failed_cases"] == 0
    assert summary["error_cases"] == 0
    assert summary["pass_rate"] == 1.0

    listed = (await client.get("/runs")).json()
    assert any(run["id"] == run_id for run in listed)

    cases_response = await client.get(f"/runs/{run_id}/cases")
    assert cases_response.status_code == 200
    cases = cases_response.json()
    assert {case["case_id"] for case in cases} == {
        "sre_payment_logs",
        "sre_refusal",
        "techqa_tool",
    }
    for case in cases:
        assert case["status"] == "passed"
        assert case["grades"]
        assert case["output"]
    payment = next(case for case in cases if case["case_id"] == "sre_payment_logs")
    names = {grade["name"] for grade in payment["grades"]}
    assert {"tool_selection", "tool_args", "output_accuracy", "citation_grounding"} <= names
    assert payment["citations"] == ["sre-payment-oom"]

    one = await client.get(f"/runs/{run_id}/cases/sre_payment_logs")
    assert one.status_code == 200
    assert one.json()["case_id"] == "sre_payment_logs"
    missing_case = await client.get(f"/runs/{run_id}/cases/nope")
    assert missing_case.status_code == 404

    budget = (await client.get(f"/runs/{run_id}/budget")).json()
    assert budget["tpd_limit"] == 1_000_000
    assert budget["tpd_used"] > 0
    assert budget["rpm_limit"] == 600
    assert budget["max_concurrency"] == 2

    compare = await client.get("/compare", params={"baseline": run_id, "candidate": run_id})
    assert compare.status_code == 200
    rows = {row["metric"]: row for row in compare.json()["rows"]}
    assert rows["pass_rate"]["baseline"] == 1.0
    assert rows["pass_rate"]["delta"] == 0.0
    assert {"tool_accuracy", "semantic_similarity", "avg_latency_ms", "tokens_used"} <= set(rows)


async def test_compare_requires_existing_runs(harness: tuple[httpx.AsyncClient, Any, Any, Any]) -> None:
    client, _app, _manager, _settings = harness
    response = await client.get(
        "/compare", params={"baseline": "run_missing", "candidate": "run_missing2"}
    )
    assert response.status_code == 404


async def test_queued_run_resumes_and_pause_resume_cancel_work(
    harness: tuple[httpx.AsyncClient, Any, Any, Any],
    slow_agent_url: str,
) -> None:
    client, _app, _manager, _settings = harness

    # A queued (autostart=false) run can be started with /resume.
    queued = await submit_run(
        client,
        slow_agent_url,
        _slow_cases(2),
        budget={"max_rpm": 600, "max_tpm": 100_000, "max_tpd": 1_000_000, "max_concurrency": 2},
        autostart=False,
        name="queued",
    )
    assert queued.status_code == 202
    queued_id = queued.json()["run_id"]
    assert (await client.get(f"/runs/{queued_id}")).json()["status"] == "queued"
    resumed = await client.post(f"/runs/{queued_id}/resume")
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "running"
    done = await wait_for_run(client, queued_id, {"completed"})
    assert done["passed_cases"] == 2
    assert done["tokens_used"] == 2 * 25

    # Pause a slow run after it starts, verify pending cases remain, then resume.
    run = await submit_run(
        client,
        slow_agent_url,
        _slow_cases(4),
        budget={"max_rpm": 600, "max_tpm": 100_000, "max_tpd": 1_000_000, "max_concurrency": 1},
        name="pauseable",
    )
    run_id = run.json()["run_id"]
    paused = await client.post(f"/runs/{run_id}/pause")
    assert paused.status_code == 200
    assert paused.json()["status"] == "paused"
    await wait_for_run(client, run_id, {"paused"})
    await asyncio.sleep(0.35)  # let any in-flight case finish
    cases = (await client.get(f"/runs/{run_id}/cases")).json()
    pending = [case for case in cases if case["status"] == "pending"]
    passed = [case for case in cases if case["status"] == "passed"]
    assert len(pending) >= 1
    assert len(pending) + len(passed) == 4

    resumed = await client.post(f"/runs/{run_id}/resume")
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "running"
    finished = await wait_for_run(client, run_id, {"completed"})
    assert finished["passed_cases"] == 4
    assert finished["completed_cases"] == 4

    # Cancel a fresh slow run mid-flight; pending cases stay pending.
    cancel_run = await submit_run(
        client,
        slow_agent_url,
        _slow_cases(6),
        budget={"max_rpm": 600, "max_tpm": 100_000, "max_tpd": 1_000_000, "max_concurrency": 1},
        name="cancellable",
    )
    cancel_id = cancel_run.json()["run_id"]
    await asyncio.sleep(0.3)
    cancelled = await client.post(f"/runs/{cancel_id}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    await asyncio.sleep(0.4)  # in-flight case is allowed to finish
    summary = (await client.get(f"/runs/{cancel_id}")).json()
    assert summary["status"] == "cancelled"
    assert summary["completed_cases"] < 6
    statuses = [case["status"] for case in (await client.get(f"/runs/{cancel_id}/cases")).json()]
    assert statuses.count("pending") >= 1


async def test_context_overflow_skips_agent_call(
    harness: tuple[httpx.AsyncClient, Any, Any, Any],
    demo_agent_url: str,
) -> None:
    client, _app, _manager, _settings = harness
    cases = [
        {
            "id": "tiny_ctx",
            "domain": "techqa",
            "input": "one two three four five six seven eight nine ten eleven twelve",
            "expected_tool": "search_kb",
        }
    ]
    response = await submit_run(
        client, demo_agent_url, cases, budget={"max_context_tokens": 5}, name="overflow"
    )
    run_id = response.json()["run_id"]
    summary = await wait_for_run(client, run_id, {"completed"})
    assert summary["overflow_cases"] == 1
    assert summary["completed_cases"] == 1
    assert summary["pass_rate"] is None
    case = (await client.get(f"/runs/{run_id}/cases/tiny_ctx")).json()
    assert case["status"] == "context_overflow"
    assert "estimated" in (case["error"] or "")
    assert case["tool_calls"] == []
    assert case["output"] == ""


async def test_budget_skip_policy_marks_case_skipped(
    harness: tuple[httpx.AsyncClient, Any, Any, Any],
    demo_agent_url: str,
) -> None:
    from conftest import TECHQA_CASES

    client, _app, _manager, _settings = harness
    response = await submit_run(
        client,
        demo_agent_url,
        TECHQA_CASES,
        budget={"max_tpd": 1, "on_budget_exceeded": "skip"},
        name="tpd skip",
    )
    run_id = response.json()["run_id"]
    summary = await wait_for_run(client, run_id, {"completed"})
    assert summary["status"] == "completed"
    assert summary["passed_cases"] == 0
    case = (await client.get(f"/runs/{run_id}/cases/techqa_tool")).json()
    assert case["status"] == "skipped"
    assert "tpd budget exceeded" in (case["error"] or "")


async def test_budget_fail_fast_policy_fails_run(
    harness: tuple[httpx.AsyncClient, Any, Any, Any],
    demo_agent_url: str,
) -> None:
    from conftest import TECHQA_CASES

    client, _app, _manager, _settings = harness
    cases = [TECHQA_CASES[0], {**TECHQA_CASES[0], "id": "techqa_second"}]
    response = await submit_run(
        client,
        demo_agent_url,
        cases,
        budget={"max_tpd": 1, "on_budget_exceeded": "fail_fast", "max_concurrency": 1},
        name="tpd fail fast",
    )
    run_id = response.json()["run_id"]
    summary = await wait_for_run(client, run_id, {"failed"})
    assert summary["status"] == "failed"
    assert "tpd budget exceeded" in (summary["error"] or "")
    statuses = {
        case["case_id"]: case["status"]
        for case in (await client.get(f"/runs/{run_id}/cases")).json()
    }
    assert statuses["techqa_tool"] == "error"
    assert statuses["techqa_second"] == "pending"


async def test_budget_pause_policy_pauses_run(
    harness: tuple[httpx.AsyncClient, Any, Any, Any],
    demo_agent_url: str,
) -> None:
    from conftest import TECHQA_CASES

    client, _app, _manager, _settings = harness
    response = await submit_run(
        client,
        demo_agent_url,
        TECHQA_CASES,
        budget={"max_tpd": 1, "on_budget_exceeded": "pause"},
        name="tpd pause",
    )
    run_id = response.json()["run_id"]
    summary = await wait_for_run(client, run_id, {"paused"})
    assert summary["status"] == "paused"
    assert "tpd budget exceeded" in (summary["paused_reason"] or "")
    # A paused run can still be cancelled for cleanup.
    cancelled = await client.post(f"/runs/{run_id}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"


async def test_agent_429_retries_then_succeeds(
    harness: tuple[httpx.AsyncClient, Any, Any, Any],
    flaky_agent_url: tuple[str, dict[str, int]],
) -> None:
    client, _app, _manager, _settings = harness
    endpoint, state = flaky_agent_url
    cases = [
        {
            "id": "recovered_case",
            "domain": "techqa",
            "input": "retry me",
            "expected_tool": "search_kb",
            "expected_output": "recovered answer for recovered_case",
            "metadata": {"match_mode": "contains"},
        }
    ]
    response = await submit_run(
        client,
        endpoint,
        cases,
        budget={"max_rpm": 600, "max_tpm": 100_000, "max_tpd": 1_000_000},
        name="429 recovery",
    )
    run_id = response.json()["run_id"]
    summary = await wait_for_run(client, run_id, {"completed"})
    assert summary["passed_cases"] == 1
    assert state["calls"] == 3
    case = (await client.get(f"/runs/{run_id}/cases/recovered_case")).json()
    assert case["status"] == "passed"
    assert case["input_tokens"] == 11
    assert case["output_tokens"] == 7


async def test_agent_http_error_marks_case_error(
    harness: tuple[httpx.AsyncClient, Any, Any, Any],
    failing_agent_url: str,
) -> None:
    client, _app, _manager, _settings = harness
    response = await submit_run(
        client, failing_agent_url, _slow_cases(1), name="agent 500"
    )
    run_id = response.json()["run_id"]
    summary = await wait_for_run(client, run_id, {"completed"})
    assert summary["status"] == "completed"
    assert summary["error_cases"] == 1
    assert summary["pass_rate"] == 0.0
    case = (await client.get(f"/runs/{run_id}/cases/slow_0")).json()
    assert case["status"] == "error"
    assert "agent HTTP 500" in (case["error"] or "")


async def test_replay_failed_only_resubmits_failed_cases(
    harness: tuple[httpx.AsyncClient, Any, Any, Any],
    demo_agent_url: str,
) -> None:
    from conftest import TECHQA_CASES

    client, _app, _manager, _settings = harness
    failing = {
        "id": "techqa_bad",
        "domain": "techqa",
        "input": TECHQA_CASES[0]["input"],
        "expected_output": "completely unrelated zebra phrase",
        "metadata": {"match_mode": "contains"},
    }
    response = await submit_run(
        client, demo_agent_url, [TECHQA_CASES[0], failing], name="has failure"
    )
    run_id = response.json()["run_id"]
    summary = await wait_for_run(client, run_id, {"completed"})
    assert summary["passed_cases"] == 1
    assert summary["failed_cases"] == 1

    replay = await client.post(f"/runs/{run_id}/replay-failed")
    assert replay.status_code == 200
    replay_id = replay.json()["run_id"]
    assert replay_id != run_id
    replayed = await wait_for_run(client, replay_id, {"completed"})
    assert replayed["total_cases"] == 1
    assert replayed["failed_cases"] == 1
    keys = [case["case_id"] for case in (await client.get(f"/runs/{replay_id}/cases")).json()]
    assert keys == ["techqa_bad"]

    done_response = await submit_run(
        client, demo_agent_url, [TECHQA_CASES[0]], name="no failures"
    )
    done_id = done_response.json()["run_id"]
    await wait_for_run(client, done_id, {"completed"})
    none_failed = await client.post(f"/runs/{done_id}/replay-failed")
    assert none_failed.status_code == 409


async def test_validation_errors_health_and_golden_endpoints(
    harness: tuple[httpx.AsyncClient, Any, Any, Any],
) -> None:
    client, _app, _manager, settings = harness

    health = (await client.get("/health")).json()
    assert health["status"] == "ok"
    assert health["database"] == "ok"

    # Agent endpoint must be http(s).
    bad_endpoint = await submit_run(
        client, "ftp://example.com/invoke", _slow_cases(1), name="bad endpoint"
    )
    assert bad_endpoint.status_code == 422

    # Invalid budget JSON and unknown budget fields are rejected.
    bad_budget = await client.post(
        "/runs",
        data={
            "name": "bad budget",
            "agent_endpoint": "http://agent/invoke",
            "budget": "{not json",
            "eval_config": "{}",
            "autostart": "false",
        },
        files={"file": ("dataset.jsonl", b'{"id":"a","input":"hello"}\n', "application/x-ndjson")},
    )
    assert bad_budget.status_code == 422
    unknown_budget = await submit_run(
        client, "http://agent/invoke", _slow_cases(1), budget={"bogus": 1}
    )
    assert unknown_budget.status_code == 422
    bad_eval = await submit_run(
        client, "http://agent/invoke", _slow_cases(1), eval_config={"bogus": True}
    )
    assert bad_eval.status_code == 422

    # Duplicate ids and unsupported extensions fail dataset validation.
    dup = await client.post(
        "/runs",
        data={
            "name": "dupe",
            "agent_endpoint": "http://agent/invoke",
            "budget": "{}",
            "eval_config": "{}",
            "autostart": "false",
        },
        files={
            "file": (
                "dupe.jsonl",
                b'{"id":"a","input":"hello"}\n{"id":"a","input":"again"}\n',
                "application/x-ndjson",
            )
        },
    )
    assert dup.status_code == 422
    assert dup.json()["errors"]
    csv_ok = await client.post(
        "/runs",
        data={
            "name": "csv",
            "agent_endpoint": "http://agent/invoke",
            "budget": "{}",
            "eval_config": "{}",
            "autostart": "false",
        },
        files={
            "file": (
                "cases.csv",
                b"id,input,domain,expect_refusal\nc1,hello world,techqa,false\n",
                "text/csv",
            )
        },
    )
    assert csv_ok.status_code == 202
    bad_ext = await client.post(
        "/runs",
        data={
            "name": "bad ext",
            "agent_endpoint": "http://agent/invoke",
            "budget": "{}",
            "eval_config": "{}",
            "autostart": "false",
        },
        files={"file": ("cases.txt", b"id,input\n", "text/plain")},
    )
    assert bad_ext.status_code == 422

    # Unknown run ids return 404.
    assert (await client.get("/runs/run_nope")).status_code == 404
    assert (await client.get("/runs/run_nope/cases")).status_code == 404
    assert (await client.get("/runs/run_nope/budget")).status_code == 404
    assert (await client.post("/runs/run_nope/pause")).status_code == 404
    assert (await client.post("/runs/run_nope/resume")).status_code == 404
    assert (await client.post("/runs/run_nope/cancel")).status_code == 404
    assert (await client.post("/runs/run_nope/replay-failed")).status_code == 404

    # Golden dataset listing/download uses configured data dir with traversal guards.
    data_dir: Path = settings.data_dir
    (data_dir / "golden_techqa.jsonl").write_text('{"id":"a","input":"hello"}\n', encoding="utf-8")
    (data_dir / "golden_sre.jsonl").write_text('{"id":"b","input":"bye"}\n', encoding="utf-8")
    (data_dir / "secret.jsonl").write_text('{"id":"c","input":"no"}\n', encoding="utf-8")
    listing = await client.get("/golden-datasets")
    assert listing.status_code == 200
    assert listing.json() == ["golden_sre.jsonl", "golden_techqa.jsonl"]
    download = await client.get("/golden-datasets/golden_techqa.jsonl")
    assert download.status_code == 200
    assert download.text == '{"id":"a","input":"hello"}\n'
    assert (await client.get("/golden-datasets/secret.jsonl")).status_code == 404
    assert (await client.get("/golden-datasets/golden_..%2Fsecret.jsonl")).status_code == 404
    assert (await client.get("/golden-datasets/nope.jsonl")).status_code == 404


async def test_budget_form_payload_roundtrip(harness: tuple[httpx.AsyncClient, Any, Any, Any]) -> None:
    client, _app, _manager, _settings = harness
    payload = json.dumps(
        {
            "max_rpm": 12,
            "max_tpm": 3456,
            "max_tpd": 7890,
            "max_context_tokens": 4096,
            "max_concurrency": 3,
            "on_budget_exceeded": "skip",
        }
    )
    listed = await client.get("/runs")  # ensure endpoint works even with no runs yet
    assert listed.status_code == 200
    # Persisted budget config is echoed on summaries (queued run doesn't start).
    response = await submit_run(
        client,
        "http://127.0.0.1:9/invoke",
        _slow_cases(1),
        budget=json.loads(payload),
        autostart=False,
        name="budget echo",
    )
    assert response.status_code == 202
    summary = (await client.get(f"/runs/{response.json()['run_id']}")).json()
    assert summary["budget"] == json.loads(payload)
    assert summary["status"] == "queued"
    assert summary["pass_rate"] is None
    # Missing run fields are 422 (FastAPI validation).
    missing = await client.post("/runs", data={"name": "no endpoint"})
    assert missing.status_code == 422

from __future__ import annotations

import json

import httpx
import pytest

from eval_obs_harness.contracts import (
    AgentResponse,
    DatasetCase,
    GraderConfig,
    ToolCall,
)
from eval_obs_harness.grading import (
    Grader,
    HashingEmbedder,
    cosine_similarity,
    detect_refusal,
    judge_case,
    normalize,
    token_f1,
)
from eval_obs_harness.llm import LLMClient, LLMError, extract_json


def response(
    output: str,
    *,
    tools: list[ToolCall] | None = None,
    contexts: list[str] | None = None,
    citations: list[str] | None = None,
) -> AgentResponse:
    return AgentResponse(
        output=output,
        tool_calls=tools or [],
        retrieved_contexts=contexts or [],
        citations=citations or [],
    )


def test_token_f1_and_normalize() -> None:
    assert normalize("  Hello,   WORLD!! ") == "hello world"
    assert token_f1("payment service oomkilled", "payment service oomkilled") == 1.0
    assert token_f1("alpha beta", "gamma delta") == 0.0
    assert 0.0 < token_f1("alpha beta gamma", "alpha beta") < 1.0


def test_refusal_detection() -> None:
    assert detect_refusal("I could not find information about this in the documentation")
    assert detect_refusal("Not enough information in the provided context.")
    assert detect_refusal("I don't know the answer to that.")
    assert detect_refusal("payment-service was OOMKilled at 04:12 UTC") is None


async def test_deterministic_tool_graders() -> None:
    case = DatasetCase(
        id="c1",
        input="q",
        expected_tool="fetch_service_logs",
        expected_args={"service": "payment-service"},
        expected_output="OOMKilled",
        metadata={"match_mode": "contains"},
    )
    grader = Grader(GraderConfig(enable_semantic=False), embedder=HashingEmbedder())
    good = response(
        "payment-service container OOMKilled (exit 137)",
        tools=[ToolCall(name="fetch_service_logs", args={"service": "payment-service"})],
    )
    report = await grader.grade(case, good)
    assert report.passed
    assert report.score("tool_selection") == 1.0
    assert report.score("tool_args") == 1.0
    assert report.score("output_accuracy") == 1.0
    # contains-mode expectations do not run semantic similarity
    assert report.score("semantic_similarity") is None

    bad = response(
        "no idea",
        tools=[ToolCall(name="search_kb", args={"query": "q"})],
    )
    bad_report = await grader.grade(case, bad)
    assert not bad_report.passed
    assert bad_report.score("tool_selection") == 0.0
    assert bad_report.score("tool_args") == 0.0


async def test_exact_args_and_token_f1_default() -> None:
    case = DatasetCase(
        id="c1",
        input="q",
        expected_tool="search_kb",
        expected_args={"query": "q", "domain": "techqa"},
        expected_output="the answer is 42",
    )
    cfg = GraderConfig(enable_semantic=False, tool_arg_match="exact")
    grader = Grader(cfg, embedder=HashingEmbedder())
    report = await grader.grade(
        case,
        response(
            "the answer is 42",
            tools=[ToolCall(name="search_kb", args={"query": "q", "domain": "techqa"})],
        ),
    )
    assert report.passed
    assert report.score("output_accuracy") == 1.0
    extra_arg = response(
        "the answer is 42",
        tools=[
            ToolCall(name="search_kb", args={"query": "q", "domain": "techqa", "top_k": 3})
        ],
    )
    assert not (await grader.grade(case, extra_arg)).passed


async def test_citation_grounding_and_refusal() -> None:
    refusal_case = DatasetCase(id="c2", input="capital of France?", expect_refusal=True)
    grader = Grader(GraderConfig(enable_semantic=False), embedder=HashingEmbedder())
    assert (await grader.grade(refusal_case, response("I could not find that."))).passed
    assert not (await grader.grade(refusal_case, response("Paris."))).passed

    grounded_case = DatasetCase(
        id="c3",
        input="q",
        reference_context="OOMKilled",
    )
    ok = response("OOMKilled", contexts=["[sre-payment-oom] OOMKilled 512Mi"], citations=["sre-payment-oom"])
    report = await grader.grade(grounded_case, ok)
    assert report.passed
    assert report.score("citation_grounding") == 1.0

    bad_cite = response("OOMKilled", contexts=["[sre-payment-oom] OOMKilled"], citations=["fake-doc"])
    assert not (await grader.grade(grounded_case, bad_cite)).passed
    no_cite = response("OOMKilled", contexts=["[sre-payment-oom] OOMKilled"])
    assert not (await grader.grade(grounded_case, no_cite)).passed


async def test_semantic_grader() -> None:
    embedder = HashingEmbedder()
    case = DatasetCase(
        id="c1", input="q", expected_output="payment-service was OOMKilled after the deploy"
    )
    grader = Grader(GraderConfig(enable_semantic=True, semantic_threshold=0.5), embedder=embedder)
    good = response("payment-service was OOMKilled after the deploy")
    report = await grader.grade(case, good)
    assert report.score("semantic_similarity") == pytest.approx(
        cosine_similarity(case.expected_output or "", good.output, embedder), abs=1e-3
    )
    assert report.passed
    unrelated = response("completely different topic about gardening")
    assert not (await grader.grade(case, unrelated)).passed


async def test_judge_parses_verdict_and_sets_critique() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "judge-model",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "faithfulness": 0.9,
                                    "relevance": 0.8,
                                    "groundedness": 0.9,
                                    "critique": "Grounded and relevant.",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    client = LLMClient(
        "https://llm.test/v1", "key", "judge-model", transport=httpx.MockTransport(handler)
    )
    case = DatasetCase(id="c1", input="q?", expected_output="OOMKilled")
    resp = response("OOMKilled", contexts=["ctx OOMKilled"], citations=["doc1"])
    grader = Grader(
        GraderConfig(enable_semantic=False, enable_judge=True, judge_threshold=0.7),
        judge_client=client,
        judge_model="judge-model",
    )
    report = await grader.grade(case, resp)
    assert report.passed
    assert report.score("judge") == pytest.approx((0.9 + 0.8 + 0.9) / 3, abs=1e-3)
    assert report.critique and "Grounded" in report.critique
    assert seen[0]["model"] == "judge-model"
    assert seen[0]["response_format"] == {"type": "json_object"}


async def test_judge_unavailable_or_error_does_not_fail_case() -> None:
    case = DatasetCase(id="c1", input="q?", expected_output="OOMKilled")
    resp = response("OOMKilled")
    no_key = LLMClient("https://llm.test/v1", None, "m")
    grader = Grader(
        GraderConfig(enable_semantic=False, enable_judge=True),
        judge_client=no_key,
    )
    report = await grader.grade(case, resp)
    assert report.passed
    judge_grade = next(g for g in report.results if g.name == "judge")
    assert judge_grade.passed is None
    assert "unavailable" in judge_grade.detail

    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream exploded")

    broken = LLMClient(
        "https://llm.test/v1", "key", "m", transport=httpx.MockTransport(failing)
    )
    grader = Grader(
        GraderConfig(enable_semantic=False, enable_judge=True), judge_client=broken
    )
    report = await grader.grade(case, resp)
    judge_grade = next(g for g in report.results if g.name == "judge")
    assert judge_grade.passed is None
    assert "judge error" in judge_grade.detail


async def test_judge_case_raises_on_bad_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not json at all"}}]},
        )

    client = LLMClient("https://llm.test/v1", "key", "m", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError):
        await judge_case(DatasetCase(id="c", input="q"), response("a"), client)


def test_extract_json_handles_fences() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('prefix {"a": {"b": 2}} suffix') == {"a": {"b": 2}}
    with pytest.raises(LLMError):
        extract_json("no braces here")

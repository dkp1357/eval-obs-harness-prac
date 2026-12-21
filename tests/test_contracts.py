from __future__ import annotations

import pytest
from pydantic import ValidationError

from eval_obs_harness.contracts import (
    AgentRequest,
    AgentResponse,
    DatasetCase,
    EvalConfig,
    JudgeVerdict,
    RunBudgetConfig,
)


def test_dataset_case_requires_id_and_input() -> None:
    with pytest.raises(ValidationError):
        DatasetCase.model_validate({"id": "x"})
    with pytest.raises(ValidationError):
        DatasetCase.model_validate({"id": " ", "input": "q"})
    case = DatasetCase.model_validate({"id": " a ", "input": " hello ", "domain": "SRE"})
    assert case.id == "a"
    assert case.input == "hello"
    assert case.domain == "sre"
    assert case.expected_tool is None
    assert case.expect_refusal is False


def test_dataset_case_optional_fields() -> None:
    case = DatasetCase(
        id="c1",
        input="q",
        expected_tool="fetch_service_logs",
        expected_args={"service": "payment-service"},
        reference_context="ctx",
        expected_output="out",
        metadata={"match_mode": "contains"},
    )
    assert case.expected_args == {"service": "payment-service"}
    assert case.metadata["match_mode"] == "contains"


def test_budget_defaults_and_validation() -> None:
    budget = RunBudgetConfig()
    assert budget.model_dump() == {
        "max_rpm": 30,
        "max_tpm": 6000,
        "max_tpd": 100000,
        "max_context_tokens": 8192,
        "max_concurrency": 2,
        "on_budget_exceeded": "pause",
    }
    with pytest.raises(ValidationError):
        RunBudgetConfig(max_rpm=0)
    with pytest.raises(ValidationError):
        RunBudgetConfig(on_budget_exceeded="explode")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RunBudgetConfig.model_validate({"max_rpm": 10, "unknown": 1})


def test_agent_contract_models() -> None:
    req = AgentRequest(run_id="run_1", case_id="c1", domain="sre", input="q", extra_field=1)
    assert req.model_dump()["input"] == "q"
    resp = AgentResponse.model_validate(
        {
            "output": "answer",
            "tool_calls": [{"name": "search_kb", "args": {"query": "q"}}],
            "retrieved_contexts": ["ctx"],
            "citations": ["doc-1"],
            "usage": {"input_tokens": 10, "output_tokens": 4},
        }
    )
    assert resp.usage.total_tokens == 14
    assert resp.tool_calls[0].name == "search_kb"
    assert AgentResponse().usage.total_tokens == 0


def test_eval_config_and_judge_verdict() -> None:
    cfg = EvalConfig()
    assert cfg.graders.enable_semantic is True
    assert cfg.graders.enable_judge is False
    verdict = JudgeVerdict(faithfulness=1.4, relevance=-0.2, groundedness=0.5, critique="ok")
    assert verdict.faithfulness == 1.0
    assert verdict.relevance == 0.0
    assert verdict.groundedness == 0.5

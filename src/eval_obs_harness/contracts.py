"""Pydantic v2 contracts shared by the harness, agents, and datasets."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RunStatus = Literal["queued", "running", "paused", "completed", "failed", "cancelled"]
CaseStatus = Literal["pending", "passed", "failed", "error", "context_overflow", "skipped"]
BudgetPolicy = Literal["pause", "fail_fast", "skip"]


class DatasetCase(BaseModel):
    """One evaluation case. Only ``id`` and ``input`` are required."""

    model_config = ConfigDict(extra="ignore")

    id: str
    input: str
    domain: str = "generic"
    expected_tool: str | None = None
    expected_args: dict[str, Any] | None = None
    reference_context: str | None = None
    expected_output: str | None = None
    expect_refusal: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "input")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value.strip()

    @field_validator("domain")
    @classmethod
    def _domain(cls, value: str) -> str:
        return value.strip().lower() or "generic"


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class Usage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class AgentRequest(BaseModel):
    """Request body sent to any HTTP agent implementing Option A."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    case_id: str
    domain: str
    input: str
    temperature: float | None = None
    input_override: str | None = None


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    output: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    retrieved_contexts: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)


class RunBudgetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_rpm: int = 30
    max_tpm: int = 6_000
    max_tpd: int = 100_000
    max_context_tokens: int = 8_192
    max_concurrency: int = 2
    on_budget_exceeded: BudgetPolicy = "pause"

    @field_validator("max_rpm", "max_tpm", "max_tpd", "max_context_tokens", "max_concurrency")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be greater than zero")
        return value


class GraderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enable_semantic: bool = True
    semantic_threshold: float = 0.5
    enable_judge: bool = False
    judge_threshold: float = 0.7
    tool_arg_match: Literal["subset", "exact"] = "subset"
    output_match: Literal["contains", "exact", "token_f1"] = "token_f1"
    output_token_f1_threshold: float = 0.3


class EvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graders: GraderConfig = Field(default_factory=GraderConfig)
    judge_model: str | None = None
    prompt_version: str = "v1"


class GradeResult(BaseModel):
    name: str
    score: float | None = None
    passed: bool | None = None
    detail: str = ""


class GradeReport(BaseModel):
    passed: bool
    results: list[GradeResult] = Field(default_factory=list)
    critique: str | None = None

    def score(self, name: str) -> float | None:
        for result in self.results:
            if result.name == name:
                return result.score
        return None


class CaseResult(BaseModel):
    run_id: str
    case_id: str
    domain: str
    status: CaseStatus
    output: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    retrieved_contexts: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    trace_id: str | None = None
    grades: list[GradeResult] = Field(default_factory=list)
    critique: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RunSummary(BaseModel):
    id: str
    name: str
    agent_endpoint: str
    status: RunStatus
    total_cases: int
    completed_cases: int
    passed_cases: int = 0
    failed_cases: int = 0
    error_cases: int = 0
    overflow_cases: int = 0
    tokens_used: int = 0
    tpd_used: int = 0
    budget: RunBudgetConfig
    eval_config: EvalConfig
    pass_rate: float | None = None
    created_at: datetime
    updated_at: datetime
    paused_reason: str | None = None
    error: str | None = None


class ComparisonRow(BaseModel):
    metric: str
    baseline: float | None = None
    candidate: float | None = None
    delta: float | None = None


class RunComparison(BaseModel):
    baseline_run: str
    candidate_run: str
    rows: list[ComparisonRow] = Field(default_factory=list)


class BudgetSnapshot(BaseModel):
    rpm_used: float = 0.0
    rpm_limit: int
    tpm_used: float = 0.0
    tpm_limit: int
    tpd_used: int
    tpd_limit: int
    in_flight: int = 0
    max_concurrency: int


class CreateRunResponse(BaseModel):
    run_id: str
    status: RunStatus


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    database: str
    telemetry: bool


class DatasetValidationError(ValueError):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("dataset validation failed: " + "; ".join(errors[:10]))


class BudgetExceeded(Exception):
    def __init__(self, kind: Literal["rpm", "tpm", "tpd"], detail: str = "") -> None:
        self.kind = kind
        self.detail = detail
        super().__init__(f"budget exceeded: {kind} {detail}".strip())


class RefusalCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refused: bool
    matched: str | None = None


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="ignore")

    faithfulness: float = 0.0
    relevance: float = 0.0
    groundedness: float = 0.0
    critique: str = ""

    @model_validator(mode="after")
    def _clamp(self) -> JudgeVerdict:
        for field in ("faithfulness", "relevance", "groundedness"):
            value = float(getattr(self, field))
            setattr(self, field, min(max(value, 0.0), 1.0))
        return self

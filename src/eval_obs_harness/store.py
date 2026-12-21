"""Read-side helpers that turn persisted rows into API/dashboard models."""

from __future__ import annotations

import statistics
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .contracts import (
    CaseResult,
    ComparisonRow,
    EvalConfig,
    GradeResult,
    RunBudgetConfig,
    RunComparison,
    RunStatus,
    RunSummary,
    ToolCall,
)
from .db import CaseResultRow, RunRow


def case_row_to_model(row: CaseResultRow) -> CaseResult:
    return CaseResult(
        run_id=row.run_id,
        case_id=row.case_id,
        domain=row.domain,
        status=row.status,  # type: ignore[arg-type]
        output=row.output,
        tool_calls=[ToolCall.model_validate(t) for t in (row.tool_calls or [])],
        retrieved_contexts=list(row.retrieved_contexts or []),
        citations=list(row.citations or []),
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        latency_ms=row.latency_ms,
        trace_id=row.trace_id,
        grades=[GradeResult.model_validate(g) for g in (row.grades or [])],
        critique=row.critique,
        error=row.error,
        created_at=row.created_at,
    )


async def case_counts(session: AsyncSession, run_id: str) -> dict[str, int]:
    rows = (
        await session.execute(
            select(CaseResultRow.status, func.count())
            .where(CaseResultRow.run_id == run_id)
            .group_by(CaseResultRow.status)
        )
    ).all()
    return {status: int(count) for status, count in rows}


def run_row_to_summary(
    row: RunRow, counts: dict[str, int], tokens_used: int = 0
) -> RunSummary:
    passed = counts.get("passed", 0)
    failed = counts.get("failed", 0)
    errored = counts.get("error", 0)
    overflow = counts.get("context_overflow", 0)
    graded = passed + failed + errored
    return RunSummary(
        id=row.id,
        name=row.name,
        agent_endpoint=row.agent_endpoint,
        status=row.status,  # type: ignore[arg-type]
        total_cases=row.total_cases,
        completed_cases=row.completed_cases,
        passed_cases=passed,
        failed_cases=failed,
        error_cases=errored,
        overflow_cases=overflow,
        tokens_used=tokens_used,
        tpd_used=row.tpd_used,
        budget=RunBudgetConfig.model_validate(row.budget or {}),
        eval_config=EvalConfig.model_validate(row.eval_config or {}),
        pass_rate=round(passed / graded, 4) if graded else None,
        created_at=row.created_at,
        updated_at=row.updated_at,
        paused_reason=row.paused_reason,
        error=row.error,
    )


async def get_run(session: AsyncSession, run_id: str) -> RunRow | None:
    return await session.get(RunRow, run_id)


async def get_run_summary(session: AsyncSession, run_id: str) -> RunSummary | None:
    row = await get_run(session, run_id)
    if row is None:
        return None
    counts = await case_counts(session, run_id)
    tokens = (
        await session.execute(
            select(func.coalesce(func.sum(CaseResultRow.input_tokens + CaseResultRow.output_tokens), 0))
            .where(CaseResultRow.run_id == run_id)
        )
    ).scalar_one()
    return run_row_to_summary(row, counts, int(tokens or 0))


async def list_runs(session: AsyncSession, limit: int = 50) -> list[RunSummary]:
    rows = (
        await session.execute(select(RunRow).order_by(RunRow.created_at.desc()).limit(limit))
    ).scalars().all()
    summaries: list[RunSummary] = []
    for row in rows:
        counts = await case_counts(session, row.id)
        tokens = (
            await session.execute(
                select(
                    func.coalesce(
                        func.sum(CaseResultRow.input_tokens + CaseResultRow.output_tokens), 0
                    )
                ).where(CaseResultRow.run_id == row.id)
            )
        ).scalar_one()
        summaries.append(run_row_to_summary(row, counts, int(tokens or 0)))
    return summaries


async def list_cases(
    session: AsyncSession, run_id: str, status: str | None = None
) -> list[CaseResult]:
    stmt = select(CaseResultRow).where(CaseResultRow.run_id == run_id)
    if status:
        stmt = stmt.where(CaseResultRow.status == status)
    stmt = stmt.order_by(CaseResultRow.id)
    rows = (await session.execute(stmt)).scalars().all()
    return [case_row_to_model(row) for row in rows]


def _metric(
    cases: list[CaseResult], grader_name: str, default: float | None = None
) -> float | None:
    scores: list[float] = []
    for case in cases:
        for grade in case.grades:
            if grade.name == grader_name and grade.score is not None:
                scores.append(grade.score)
    return round(statistics.fmean(scores), 4) if scores else default


async def compare_runs(
    session: AsyncSession, baseline_id: str, candidate_id: str
) -> RunComparison:
    baseline = await get_run_summary(session, baseline_id)
    candidate = await get_run_summary(session, candidate_id)
    if baseline is None or candidate is None:
        missing = baseline_id if baseline is None else candidate_id
        raise KeyError(f"run not found: {missing}")

    baseline_cases = await list_cases(session, baseline_id)
    candidate_cases = await list_cases(session, candidate_id)

    def latency(cases: list[CaseResult]) -> float | None:
        values = [c.latency_ms for c in cases if c.status in {"passed", "failed"}]
        return round(statistics.fmean(values), 2) if values else None

    def utilization(cases: list[CaseResult], max_ctx: int) -> float | None:
        values = [
            (c.input_tokens + c.output_tokens) / max_ctx
            for c in cases
            if c.status in {"passed", "failed"} and (c.input_tokens + c.output_tokens) > 0
        ]
        return round(statistics.fmean(values), 4) if values else None

    pairs: list[tuple[str, float | None, float | None]] = [
        ("pass_rate", baseline.pass_rate, candidate.pass_rate),
        (
            "tool_accuracy",
            _metric(baseline_cases, "tool_selection"),
            _metric(candidate_cases, "tool_selection"),
        ),
        ("faithfulness", _metric(baseline_cases, "judge"), _metric(candidate_cases, "judge")),
        (
            "semantic_similarity",
            _metric(baseline_cases, "semantic_similarity"),
            _metric(candidate_cases, "semantic_similarity"),
        ),
        ("avg_latency_ms", latency(baseline_cases), latency(candidate_cases)),
        ("tokens_used", float(baseline.tokens_used), float(candidate.tokens_used)),
        (
            "context_utilization",
            utilization(baseline_cases, baseline.budget.max_context_tokens),
            utilization(candidate_cases, candidate.budget.max_context_tokens),
        ),
    ]
    rows: list[ComparisonRow] = []
    for name, base, cand in pairs:
        delta: float | None = None
        if base is not None and cand is not None:
            delta = round(cand - base, 4)
        rows.append(ComparisonRow(metric=name, baseline=base, candidate=cand, delta=delta))
    return RunComparison(baseline_run=baseline_id, candidate_run=candidate_id, rows=rows)


def run_status_is_terminal(status: RunStatus) -> bool:
    return status in {"completed", "failed", "cancelled"}


def as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

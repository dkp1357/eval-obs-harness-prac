"""Async run executor: budgets, HTTP agent invocation, grading, persistence."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from sqlalchemy import select, update

from .budget import RunBudget, estimate_tokens
from .config import Settings
from .contracts import (
    AgentRequest,
    AgentResponse,
    BudgetExceeded,
    BudgetSnapshot,
    DatasetCase,
    EvalConfig,
    GradeReport,
    RunBudgetConfig,
    RunStatus,
)
from .dataset import dump_jsonl, load_dataset_file
from .db import CaseResultRow, Database, RunRow, new_id, utcnow
from .grading import Grader
from .llm import build_llm_client
from .telemetry import Telemetry

LOG = logging.getLogger(__name__)


class AgentInvokeError(RuntimeError):
    pass


def agent_label(endpoint: str) -> str:
    parsed = urlparse(endpoint)
    return parsed.netloc or parsed.path or "agent"


class RunManager:
    def __init__(
        self,
        db: Database,
        telemetry: Telemetry,
        settings: Settings,
        *,
        agent_transport: httpx.AsyncBaseTransport | None = None,
        judge_transport: httpx.AsyncBaseTransport | None = None,
        embedder: Any = None,
    ) -> None:
        self.db = db
        self.telemetry = telemetry
        self.settings = settings
        self.agent_transport = agent_transport
        self.judge_transport = judge_transport
        self.embedder = embedder
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._budgets: dict[str, RunBudget] = {}
        self._pause: dict[str, asyncio.Event] = {}
        self._cancel: dict[str, asyncio.Event] = {}
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ CRUD
    async def create_run(
        self,
        *,
        name: str,
        agent_endpoint: str,
        cases: list[DatasetCase],
        budget: RunBudgetConfig,
        eval_config: EvalConfig,
    ) -> str:
        run_id = new_id("run")
        snapshot = self.settings.runs_dir / run_id / "dataset.jsonl"
        dump_jsonl(cases, snapshot)
        async with self.db.session_factory() as session:
            session.add(
                RunRow(
                    id=run_id,
                    name=name or run_id,
                    agent_endpoint=agent_endpoint,
                    dataset_path=str(snapshot),
                    budget=budget.model_dump(),
                    eval_config=eval_config.model_dump(),
                    status="queued",
                    total_cases=len(cases),
                )
            )
            session.add_all(
                [
                    CaseResultRow(
                        run_id=run_id,
                        case_id=case.id,
                        domain=case.domain,
                        status="pending",
                        input_text=case.input,
                    )
                    for case in cases
                ]
            )
            await session.commit()
        LOG.info(
            "run created",
            extra={"run_id": run_id, "event": "run_created", "detail": f"{len(cases)} cases"},
        )
        return run_id

    async def start(self, run_id: str) -> bool:
        async with self._lock:
            task = self._tasks.get(run_id)
            if task is not None and not task.done():
                return False
            async with self.db.session_factory() as session:
                row = await session.get(RunRow, run_id)
                if row is None:
                    raise KeyError(run_id)
                if row.status in {"completed", "cancelled"}:
                    return False
                row.status = "running"
                row.error = None
                row.paused_reason = None
                await session.commit()
            self._pause[run_id] = asyncio.Event()
            self._cancel[run_id] = asyncio.Event()
            self._tasks[run_id] = asyncio.create_task(self._execute(run_id), name=f"run:{run_id}")
            return True

    async def pause(self, run_id: str, reason: str = "paused by user") -> bool:
        async with self.db.session_factory() as session:
            row = await session.get(RunRow, run_id)
            if row is None:
                raise KeyError(run_id)
            if row.status in {"completed", "cancelled", "failed"}:
                return False
            row.status = "paused"
            row.paused_reason = reason
            await session.commit()
        event = self._pause.setdefault(run_id, asyncio.Event())
        event.set()
        return True

    async def resume(self, run_id: str) -> bool:
        async with self.db.session_factory() as session:
            row = await session.get(RunRow, run_id)
            if row is None:
                raise KeyError(run_id)
            if row.status not in {"paused", "queued"}:
                return False
        # Replace the gates first so the old task (if still draining in-flight
        # cases) observes the old set events and exits, then start a fresh task.
        self._pause[run_id] = asyncio.Event()
        self._cancel[run_id] = asyncio.Event()
        task = self._tasks.get(run_id)
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
            except (TimeoutError, asyncio.CancelledError, Exception):
                if not task.done():
                    return False
        return await self.start(run_id)

    async def cancel(self, run_id: str) -> bool:
        async with self.db.session_factory() as session:
            row = await session.get(RunRow, run_id)
            if row is None:
                raise KeyError(run_id)
            if row.status in {"completed", "cancelled"}:
                return False
            row.status = "cancelled"
            row.paused_reason = None
            await session.commit()
        self._cancel.setdefault(run_id, asyncio.Event()).set()
        self._pause.setdefault(run_id, asyncio.Event()).set()
        return True

    def budget_snapshot(
        self, run_id: str, budget: RunBudgetConfig, *, tpd_used: int = 0
    ) -> BudgetSnapshot:
        live = self._budgets.get(run_id)
        if live is not None:
            return live.snapshot()
        return BudgetSnapshot(
            rpm_limit=budget.max_rpm,
            tpm_limit=budget.max_tpm,
            tpd_used=tpd_used,
            tpd_limit=budget.max_tpd,
            max_concurrency=budget.max_concurrency,
        )

    async def shutdown(self) -> None:
        for event in self._cancel.values():
            event.set()
        tasks = [t for t in self._tasks.values() if not t.done()]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError, Exception):
                await task

    async def recover(self) -> int:
        return await self.db.mark_orphaned_runs_paused()

    # ------------------------------------------------------------- execution
    async def _execute(self, run_id: str) -> None:
        try:
            async with self.db.session_factory() as session:
                run = await session.get(RunRow, run_id)
                if run is None:
                    return
                budget_cfg = RunBudgetConfig.model_validate(run.budget)
                eval_config = EvalConfig.model_validate(run.eval_config)
                endpoint = run.agent_endpoint
                dataset_path = Path(run.dataset_path)
                pending_rows = (
                    await session.execute(
                        select(CaseResultRow.case_id).where(
                            CaseResultRow.run_id == run_id, CaseResultRow.status == "pending"
                        )
                    )
                ).scalars().all()
                tpd_used, tpd_window = run.tpd_used, run.tpd_window

            all_cases = {case.id: case for case in load_dataset_file(dataset_path)}
            pending = [all_cases[cid] for cid in pending_rows if cid in all_cases]
            if not pending:
                await self._finish_run(run_id, budget_cfg)
                return

            budget = RunBudget(budget_cfg, tpd_used=tpd_used, tpd_window=tpd_window or None)
            self._budgets[run_id] = budget
            pause_event = self._pause.setdefault(run_id, asyncio.Event())
            cancel_event = self._cancel.setdefault(run_id, asyncio.Event())
            stop_event = asyncio.Event()
            label = agent_label(endpoint)
            grader = self._build_grader(eval_config)

            queue: asyncio.Queue[DatasetCase] = asyncio.Queue()
            for case in pending:
                queue.put_nowait(case)

            timeout = httpx.Timeout(self.settings.agent_timeout_seconds)
            async with httpx.AsyncClient(
                timeout=timeout, transport=self.agent_transport
            ) as client:

                async def worker() -> None:
                    while True:
                        if cancel_event.is_set() or pause_event.is_set() or stop_event.is_set():
                            return
                        try:
                            case = queue.get_nowait()
                        except asyncio.QueueEmpty:
                            return
                        await self._process_case(
                            run_id=run_id,
                            case=case,
                            endpoint=endpoint,
                            budget=budget,
                            grader=grader,
                            label=label,
                            client=client,
                            stop_event=stop_event,
                        )

                workers = [
                    asyncio.create_task(worker(), name=f"run:{run_id}:worker{i}")
                    for i in range(budget_cfg.max_concurrency)
                ]
                await asyncio.gather(*workers)

            await self._persist_budget(run_id, budget)
            if cancel_event.is_set() or pause_event.is_set() or stop_event.is_set():
                LOG.info("run stopped early", extra={"run_id": run_id, "event": "run_stopped"})
                return
            await self._finish_run(run_id, budget_cfg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            LOG.exception("run crashed", extra={"run_id": run_id, "event": "run_crashed"})
            await self._set_run_status(run_id, "failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            self._budgets.pop(run_id, None)

    async def _process_case(
        self,
        *,
        run_id: str,
        case: DatasetCase,
        endpoint: str,
        budget: RunBudget,
        grader: Grader,
        label: str,
        client: httpx.AsyncClient,
        stop_event: asyncio.Event,
    ) -> None:
        started = time.perf_counter()
        with self.telemetry.span(
            "eval.case",
            {
                "run_id": run_id,
                "case_id": case.id,
                "domain": case.domain,
                "agent": label,
            },
        ) as case_span:
            try:
                est_input = estimate_tokens(case.input)
                max_ctx = budget.config.max_context_tokens
                self.telemetry.record_context_utilization(
                    label, case.domain, min(est_input / max_ctx, 10.0)
                )
                if est_input > max_ctx:
                    self.telemetry.record_overflow(label, case.domain)
                    case_span.set_attribute("eval.status", "context_overflow")
                    await self._update_case(
                        run_id,
                        case.id,
                        status="context_overflow",
                        error=f"estimated {est_input} input tokens > {max_ctx}",
                        latency_ms=(time.perf_counter() - started) * 1000,
                    )
                    await self._bump_completed(run_id)
                    return

                reserve = est_input + 512
                try:
                    async with budget.slot(reserve) as slot:
                        response, latency_ms = await self._invoke(
                            run_id=run_id,
                            case=case,
                            endpoint=endpoint,
                            client=client,
                            label=label,
                        )
                        actual = response.usage.total_tokens or reserve
                        slot.reconcile(actual)
                except BudgetExceeded as exc:
                    await self._handle_budget_exceeded(run_id, case, budget, exc, stop_event)
                    return

                self.telemetry.record_rate_limit_wait(label, slot.waited_seconds)
                self.telemetry.record_tokens(
                    label, case.domain, "agent", "input", response.usage.input_tokens
                )
                self.telemetry.record_tokens(
                    label, case.domain, "agent", "output", response.usage.output_tokens
                )
                self.telemetry.record_steps(label, case.domain, len(response.tool_calls))
                for call in response.tool_calls:
                    self.telemetry.record_tool_call(
                        label, call.name, "error" if call.error else "ok"
                    )

                report = await grader.grade(case, response)
                trace_id = self.telemetry.current_trace_id()
                status = "passed" if report.passed else "failed"
                case_span.set_attribute("eval.status", status)
                case_span.set_attribute("eval.trace_id", trace_id or "")
                await self._persist_case(
                    run_id, case, response, report, status, latency_ms, trace_id
                )
                self.telemetry.record_case_duration(
                    label, case.domain, status, latency_ms / 1000.0
                )
                LOG.info(
                    "case graded",
                    extra={
                        "run_id": run_id,
                        "case_id": case.id,
                        "domain": case.domain,
                        "status": status,
                        "trace_id": trace_id,
                        "event": "case_graded",
                    },
                )
            except Exception as exc:
                LOG.exception(
                    "case failed", extra={"run_id": run_id, "case_id": case.id, "event": "case_error"}
                )
                case_span.set_attribute("eval.status", "error")
                await self._update_case(
                    run_id,
                    case.id,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
                await self._bump_completed(run_id)

    async def _invoke(
        self,
        *,
        run_id: str,
        case: DatasetCase,
        endpoint: str,
        client: httpx.AsyncClient,
        label: str,
    ) -> tuple[AgentResponse, float]:
        payload = AgentRequest(
            run_id=run_id, case_id=case.id, domain=case.domain, input=case.input
        ).model_dump()
        attempts = max(0, self.settings.max_429_retries)
        started = time.perf_counter()
        with self.telemetry.span(
            "agent_invoke",
            {"http.request.method": "POST", "url.full": endpoint, "agent": label},
            kind=None,
        ) as span:
            headers = {"content-type": "application/json", "x-harness-run-id": run_id}
            self.telemetry.inject(headers)
            for attempt in range(attempts + 1):
                response = await client.post(endpoint, json=payload, headers=headers)
                span.set_attribute("http.response.status_code", response.status_code)
                if response.status_code == 429:
                    self.telemetry.record_429(label)
                    if attempt >= attempts:
                        raise AgentInvokeError("agent returned 429 after retries")
                    delay = self._retry_delay(response, attempt)
                    LOG.warning(
                        "agent 429, backing off",
                        extra={
                            "run_id": run_id,
                            "case_id": case.id,
                            "event": "agent_429",
                            "detail": f"{delay:.2f}s",
                        },
                    )
                    await asyncio.sleep(delay)
                    continue
                if response.status_code >= 400:
                    raise AgentInvokeError(
                        f"agent HTTP {response.status_code}: {response.text[:400]}"
                    )
                try:
                    body = response.json()
                except ValueError as exc:
                    raise AgentInvokeError(f"agent returned non-JSON: {exc}") from exc
                parsed = AgentResponse.model_validate(body)
                span.set_attribute("agent.tool_calls", len(parsed.tool_calls))
                span.set_attribute("agent.tokens", parsed.usage.total_tokens)
                return parsed, (time.perf_counter() - started) * 1000
        raise AgentInvokeError("agent invocation failed")

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("retry-after")
        base = self.settings.retry_base_seconds * (2**attempt)
        delay: float | None = None
        if retry_after:
            try:
                delay = float(retry_after)
            except ValueError:
                delay = None
        if delay is None:
            delay = base
        jitter = random.uniform(0, max(0.05, delay * 0.25))
        return min(self.settings.retry_max_seconds, delay + jitter)

    async def _handle_budget_exceeded(
        self,
        run_id: str,
        case: DatasetCase,
        budget: RunBudget,
        exc: BudgetExceeded,
        stop_event: asyncio.Event,
    ) -> None:
        policy = budget.config.on_budget_exceeded
        reason = f"{exc.kind} budget exceeded: {exc.detail}"
        LOG.warning(
            "budget exceeded",
            extra={"run_id": run_id, "case_id": case.id, "event": "budget_exceeded", "detail": reason},
        )
        if policy == "skip":
            await self._update_case(run_id, case.id, status="skipped", error=reason)
            await self._bump_completed(run_id)
            return
        if policy == "fail_fast":
            await self._update_case(run_id, case.id, status="error", error=reason)
            await self._bump_completed(run_id)
            stop_event.set()
            await self._set_run_status(run_id, "failed", error=reason)
            return
        stop_event.set()
        await self._set_run_status(run_id, "paused", reason=reason)

    # ------------------------------------------------------------ persistence
    async def _persist_case(
        self,
        run_id: str,
        case: DatasetCase,
        response: AgentResponse,
        report: GradeReport,
        status: str,
        latency_ms: float,
        trace_id: str | None,
    ) -> None:
        async with self.db.session_factory() as session:
            await session.execute(
                update(CaseResultRow)
                .where(CaseResultRow.run_id == run_id, CaseResultRow.case_id == case.id)
                .values(
                    status=status,
                    output=response.output,
                    tool_calls=[call.model_dump() for call in response.tool_calls],
                    retrieved_contexts=response.retrieved_contexts,
                    citations=response.citations,
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    latency_ms=round(latency_ms, 2),
                    trace_id=trace_id,
                    grades=[g.model_dump() for g in report.results],
                    critique=report.critique,
                    error=None,
                )
            )
            await session.execute(
                update(RunRow)
                .where(RunRow.id == run_id)
                .values(
                    completed_cases=RunRow.completed_cases + 1,
                    updated_at=utcnow(),
                )
            )
            await session.commit()

    async def _update_case(
        self,
        run_id: str,
        case_id: str,
        *,
        status: str,
        error: str | None = None,
        latency_ms: float | None = None,
    ) -> None:
        values: dict[str, Any] = {"status": status, "error": error}
        if latency_ms is not None:
            values["latency_ms"] = round(latency_ms, 2)
        async with self.db.session_factory() as session:
            await session.execute(
                update(CaseResultRow)
                .where(CaseResultRow.run_id == run_id, CaseResultRow.case_id == case_id)
                .values(**values)
            )
            await session.commit()

    async def _bump_completed(self, run_id: str) -> None:
        async with self.db.session_factory() as session:
            await session.execute(
                update(RunRow)
                .where(RunRow.id == run_id)
                .values(completed_cases=RunRow.completed_cases + 1, updated_at=utcnow())
            )
            await session.commit()

    async def _persist_budget(self, run_id: str, budget: RunBudget) -> None:
        async with self.db.session_factory() as session:
            await session.execute(
                update(RunRow)
                .where(RunRow.id == run_id)
                .values(tpd_used=budget.tpd_used, tpd_window=budget.tpd_window, updated_at=utcnow())
            )
            await session.commit()

    async def _set_run_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        reason: str | None = None,
        error: str | None = None,
    ) -> None:
        async with self.db.session_factory() as session:
            await session.execute(
                update(RunRow)
                .where(RunRow.id == run_id)
                .values(
                    status=status,
                    paused_reason=reason,
                    error=error,
                    updated_at=utcnow(),
                )
            )
            await session.commit()

    async def _finish_run(self, run_id: str, budget_cfg: RunBudgetConfig) -> None:
        async with self.db.session_factory() as session:
            run = await session.get(RunRow, run_id)
            if run is None:
                return
            statuses = (
                await session.execute(
                    select(CaseResultRow.status).where(CaseResultRow.run_id == run_id)
                )
            ).scalars().all()
            tool_calls = (
                await session.execute(
                    select(CaseResultRow.tool_calls).where(CaseResultRow.run_id == run_id)
                )
            ).scalars().all()
            run.status = "completed"
            run.completed_cases = sum(1 for s in statuses if s != "pending")
            run.updated_at = utcnow()
            await session.commit()
            label = agent_label(run.agent_endpoint)

        graded = sum(1 for s in statuses if s in {"passed", "failed"})
        passed = sum(1 for s in statuses if s == "passed")
        rate = passed / graded if graded else 0.0
        self.telemetry.record_pass_rate(label, rate)

        calls = [call for group in tool_calls for call in (group or [])]
        errored = sum(1 for call in calls if call.get("error"))
        if calls:
            self.telemetry.record_tool_error_rate(label, errored / len(calls))
        LOG.info(
            "run completed",
            extra={
                "run_id": run_id,
                "event": "run_completed",
                "detail": f"pass_rate={rate:.3f} cases={len(statuses)}",
            },
        )

    def _build_grader(self, eval_config: EvalConfig) -> Grader:
        judge_model = (
            eval_config.judge_model or self.settings.judge_model or self.settings.llm_model
        )
        judge_client = build_llm_client(
            self.settings.llm_api_key,
            self.settings.llm_base_url,
            judge_model,
            self.settings.llm_timeout_seconds,
            transport=self.judge_transport,
        )
        return Grader(
            eval_config.graders,
            judge_client=judge_client,
            judge_model=judge_model,
            embedder=self.embedder,
        )


def now_iso() -> str:
    return datetime.now(UTC).isoformat()

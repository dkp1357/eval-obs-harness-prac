"""FastAPI harness service: run orchestration API for the dashboard and CI."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select, text

from . import __version__
from .config import Settings, get_settings
from .contracts import (
    BudgetSnapshot,
    CaseResult,
    CreateRunResponse,
    DatasetValidationError,
    EvalConfig,
    HealthResponse,
    RunBudgetConfig,
    RunComparison,
    RunSummary,
)
from .dataset import load_dataset_file, parse_dataset
from .db import CaseResultRow, Database
from .runner import RunManager
from .store import (
    case_row_to_model,
    compare_runs,
    get_run,
    get_run_summary,
    list_cases,
    list_runs,
)
from .telemetry import Telemetry, setup_telemetry

LOG = logging.getLogger(__name__)


def _parse_json_form(raw: str, model: type[Any], field: str) -> Any:
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"{field} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail=f"{field} must be a JSON object")
    try:
        return model.model_validate(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"{field} invalid: {exc}") from exc


def create_app(
    *,
    settings: Settings | None = None,
    manager: RunManager | None = None,
    db: Database | None = None,
    telemetry: Telemetry | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    owned = manager is None
    if telemetry is None:
        telemetry = setup_telemetry(cfg.service_name)
    if db is None:
        db = Database(cfg.database_url)
    if manager is None:
        manager = RunManager(db, telemetry, cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if owned:
            await db.init()
            recovered = await manager.recover()
            if recovered:
                LOG.info("recovered %s orphaned runs", recovered)
        yield
        if owned:
            await manager.shutdown()
            await db.dispose()
            telemetry.shutdown()

    app = FastAPI(
        title="Agentic AI Evaluation & Observability Harness",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.db = db
    app.state.manager = manager
    app.state.telemetry = telemetry

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        database = "ok"
        try:
            async with db.session_factory() as session:
                await session.execute(text("SELECT 1"))
        except Exception as exc:  # pragma: no cover
            database = f"error: {exc}"
        return HealthResponse(
            status="ok" if database == "ok" else "degraded",
            version=__version__,
            database=database,
            telemetry=telemetry.enabled,
        )

    @app.post("/runs", response_model=CreateRunResponse, status_code=202)
    async def create_run(
        file: UploadFile = File(...),
        agent_endpoint: str = Form(...),
        name: str = Form(""),
        budget: str = Form("{}"),
        eval_config: str = Form("{}"),
        autostart: bool = Form(True),
    ) -> CreateRunResponse:
        endpoint = agent_endpoint.strip()
        if not endpoint.startswith(("http://", "https://")):
            raise HTTPException(status_code=422, detail="agent_endpoint must be an http(s) URL")
        budget_cfg = _parse_json_form(budget, RunBudgetConfig, "budget")
        eval_cfg = _parse_json_form(eval_config, EvalConfig, "eval_config")
        raw = await file.read()
        try:
            cases = parse_dataset(file.filename or "dataset.jsonl", raw)
        except DatasetValidationError as exc:
            return JSONResponse(
                status_code=422,
                content={"detail": "dataset validation failed", "errors": exc.errors},
            )  # type: ignore[return-value]
        if len(cases) > 2000:
            raise HTTPException(status_code=422, detail="datasets are capped at 2000 cases")
        run_id = await manager.create_run(
            name=name or f"run-{file.filename}",
            agent_endpoint=endpoint,
            cases=cases,
            budget=budget_cfg,
            eval_config=eval_cfg,
        )
        if autostart:
            await manager.start(run_id)
        return CreateRunResponse(run_id=run_id, status="running" if autostart else "queued")

    @app.get("/runs", response_model=list[RunSummary])
    async def runs(limit: int = Query(50, ge=1, le=500)) -> list[RunSummary]:
        async with db.session_factory() as session:
            return await list_runs(session, limit)

    @app.get("/runs/{run_id}", response_model=RunSummary)
    async def run_detail(run_id: str) -> RunSummary:
        async with db.session_factory() as session:
            summary = await get_run_summary(session, run_id)
        if summary is None:
            raise HTTPException(status_code=404, detail="run not found")
        return summary

    @app.get("/runs/{run_id}/budget", response_model=BudgetSnapshot)
    async def run_budget(run_id: str) -> BudgetSnapshot:
        async with db.session_factory() as session:
            row = await get_run(session, run_id)
        if row is None:
            raise HTTPException(status_code=404, detail="run not found")
        cfg = RunBudgetConfig.model_validate(row.budget or {})
        return manager.budget_snapshot(run_id, cfg, tpd_used=row.tpd_used)

    @app.get("/runs/{run_id}/cases", response_model=list[CaseResult])
    async def run_cases(run_id: str, status: str | None = None) -> list[CaseResult]:
        async with db.session_factory() as session:
            if await get_run(session, run_id) is None:
                raise HTTPException(status_code=404, detail="run not found")
            return await list_cases(session, run_id, status)

    @app.get("/runs/{run_id}/cases/{case_id}", response_model=CaseResult)
    async def run_case(run_id: str, case_id: str) -> CaseResult:
        async with db.session_factory() as session:
            row = (
                await session.execute(
                    select(CaseResultRow).where(
                        CaseResultRow.run_id == run_id, CaseResultRow.case_id == case_id
                    )
                )
            ).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404, detail="case not found")
        return case_row_to_model(row)

    @app.post("/runs/{run_id}/pause", response_model=RunSummary)
    async def pause_run(run_id: str) -> RunSummary:
        try:
            await manager.pause(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="run not found") from exc
        return await run_detail(run_id)

    @app.post("/runs/{run_id}/resume", response_model=RunSummary)
    async def resume_run(run_id: str) -> RunSummary:
        try:
            started = await manager.resume(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="run not found") from exc
        if not started:
            raise HTTPException(status_code=409, detail="run cannot be resumed")
        return await run_detail(run_id)

    @app.post("/runs/{run_id}/cancel", response_model=RunSummary)
    async def cancel_run(run_id: str) -> RunSummary:
        try:
            await manager.cancel(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="run not found") from exc
        return await run_detail(run_id)

    @app.post("/runs/{run_id}/replay-failed", response_model=CreateRunResponse)
    async def replay_failed(run_id: str, autostart: bool = True) -> CreateRunResponse:
        async with db.session_factory() as session:
            source = await get_run(session, run_id)
            if source is None:
                raise HTTPException(status_code=404, detail="run not found")
            failed_ids = (
                await session.execute(
                    select(CaseResultRow.case_id).where(
                        CaseResultRow.run_id == run_id,
                        CaseResultRow.status.in_(["failed", "error", "context_overflow"]),
                    )
                )
            ).scalars().all()
            budget = RunBudgetConfig.model_validate(source.budget or {})
            eval_cfg = EvalConfig.model_validate(source.eval_config or {})
            endpoint = source.agent_endpoint
            source_name = source.name
            dataset_path = source.dataset_path
        if not failed_ids:
            raise HTTPException(status_code=409, detail="no failed cases to replay")
        try:
            all_cases = {c.id: c for c in load_dataset_file(dataset_path)}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"dataset snapshot unreadable: {exc}") from exc
        subset = [all_cases[cid] for cid in failed_ids if cid in all_cases]
        new_run_id = await manager.create_run(
            name=f"replay of {source_name} ({len(subset)} failed)",
            agent_endpoint=endpoint,
            cases=subset,
            budget=budget,
            eval_config=eval_cfg,
        )
        if autostart:
            await manager.start(new_run_id)
        return CreateRunResponse(
            run_id=new_run_id, status="running" if autostart else "queued"
        )

    @app.get("/compare", response_model=RunComparison)
    async def compare(
        baseline: str = Query(...), candidate: str = Query(...)
    ) -> RunComparison:
        async with db.session_factory() as session:
            try:
                return await compare_runs(session, baseline, candidate)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/golden-datasets", response_model=list[str])
    async def golden_datasets() -> list[str]:
        return sorted(p.name for p in cfg.data_dir.glob("golden_*.jsonl"))

    @app.get("/golden-datasets/{name}")
    async def golden_dataset(name: str) -> Any:
        from fastapi.responses import FileResponse

        if "/" in name or "\\" in name or not name.startswith("golden_") or not name.endswith(".jsonl"):
            raise HTTPException(status_code=404, detail="unknown golden dataset")
        path = cfg.data_dir / name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="unknown golden dataset")
        return FileResponse(path, media_type="application/x-ndjson", filename=name)

    return app


app = create_app()


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run("eval_obs_harness.api:app", host="0.0.0.0", port=8000)

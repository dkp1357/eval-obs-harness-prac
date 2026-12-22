"""NiceGUI dashboard for the Agentic AI Evaluation & Observability Harness.

Thin HTTP client of the FastAPI harness service (``HARNESS_API_URL``). It never
imports the runner: run control, persistence and grading stay server-side.
"""

from __future__ import annotations

import json
import os
from contextlib import suppress
from typing import Any
from urllib.parse import quote

import httpx
from nicegui import ui

API_URL = os.environ.get("HARNESS_API_URL", "http://localhost:8000").rstrip("/")
GRAFANA_URL = os.environ.get("GRAFANA_URL", "http://localhost:3000").rstrip("/")
TEMPO_DATASOURCE_UID = os.environ.get("TEMPO_DATASOURCE_UID", "tempo")
DEMO_AGENT_URL = os.environ.get("DEMO_AGENT_URL", "http://localhost:8001/invoke")

STATUS_COLORS = {
    "passed": "green",
    "failed": "red",
    "error": "deep-orange",
    "context_overflow": "purple",
    "skipped": "grey",
    "pending": "blue-grey",
    "queued": "blue-grey",
    "running": "blue",
    "paused": "amber",
    "completed": "green",
    "cancelled": "grey",
    "failed_run": "red",
}


async def api_call(method: str, path: str, **kwargs: Any) -> Any:
    async with httpx.AsyncClient(base_url=API_URL, timeout=120) as client:
        response = await client.request(method, path, **kwargs)
        if response.status_code >= 400:
            detail: Any = response.text
            with suppress(Exception):
                detail = response.json().get("detail", detail)
            raise RuntimeError(str(detail))
        return response.json()


async def api_bytes(path: str) -> bytes:
    async with httpx.AsyncClient(base_url=API_URL, timeout=120) as client:
        response = await client.get(path)
        response.raise_for_status()
        return response.content


def tempo_url(trace_id: str | None) -> str | None:
    if not trace_id:
        return None
    left = {
        "datasource": TEMPO_DATASOURCE_UID,
        "queries": [{"queryType": "traceql", "query": trace_id}],
        "range": {"from": "now-24h", "to": "now"},
    }
    return f"{GRAFANA_URL}/explore?left={quote(json.dumps(left))}"


def _status_badge(status: str) -> None:
    ui.badge(status, color=STATUS_COLORS.get(status, "grey")).props("rounded")


def _shell() -> None:
    with ui.header().classes("items-center justify-between bg-slate-900 text-white px-6"):
        ui.label("Agentic AI Evaluation & Observability Harness").classes("text-lg font-semibold")
        with ui.row().classes("gap-6"):
            ui.link("New Run / Runs", "/").classes("text-white no-underline")
            ui.link("Compare", "/compare").classes("text-white no-underline")


def _metric_text(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


# --------------------------------------------------------------------- home
@ui.page("/", response_timeout=60)
async def index_page() -> None:
    _shell()

    dataset_state: dict[str, Any] = {"name": None, "bytes": None}
    golden_options: list[str] = []
    try:
        golden_options = await api_call("GET", "/golden-datasets")
    except Exception as exc:
        ui.notify(f"Harness API unavailable at {API_URL}: {exc}", type="warning")

    with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-6"):
        with ui.card().classes("w-full"):
            ui.label("Run Configurator").classes("text-xl font-semibold")
            with ui.grid(columns=3).classes("w-full gap-4"):
                name_input = ui.input("Run name", value="techqa-baseline").classes("w-full")
                endpoint_input = ui.input("Agent endpoint", value=DEMO_AGENT_URL).classes(
                    "w-full"
                )
                golden_select = ui.select(
                    golden_options, label="Golden dataset (or upload below)"
                ).classes("w-full")
                rpm_input = ui.number("max_rpm", value=30, min=1).classes("w-full")
                tpm_input = ui.number("max_tpm", value=6000, min=1).classes("w-full")
                tpd_input = ui.number("max_tpd", value=100000, min=1).classes("w-full")
                ctx_input = ui.number("max_context_tokens", value=8192, min=1).classes("w-full")
                conc_input = ui.number("max_concurrency", value=2, min=1).classes("w-full")
                policy_select = ui.select(
                    ["pause", "fail_fast", "skip"],
                    label="on_budget_exceeded",
                    value="pause",
                ).classes("w-full")
                semantic_check = ui.checkbox("Semantic grader", value=True)
                judge_check = ui.checkbox("LLM-as-a-Judge", value=False)
                judge_model_input = ui.input("Judge model (optional)").classes("w-full")

            upload_status = ui.label("No dataset selected").classes("text-sm text-gray-600")

            def on_upload(event: Any) -> None:
                try:
                    raw = event.content.read()
                except Exception:
                    raw = getattr(event, "content", b"")
                dataset_state["name"] = event.name
                dataset_state["bytes"] = raw
                golden_select.value = None
                upload_status.set_text(f"Uploaded {event.name} ({len(raw)} bytes)")

            def on_golden_change(event: Any) -> None:
                if event.value:
                    dataset_state["name"] = event.value
                    dataset_state["bytes"] = None
                    upload_status.set_text(f"Using golden dataset {event.value}")

            golden_select.on_value_change(on_golden_change)
            ui.upload(label="Upload .jsonl or .csv", on_upload=on_upload, auto_upload=True).classes(
                "w-full"
            )

            async def start_run() -> None:
                if not dataset_state["name"]:
                    ui.notify("Select a golden dataset or upload a file first", type="warning")
                    return
                name = dataset_state["name"]
                raw = dataset_state["bytes"]
                if raw is None:
                    try:
                        raw = await api_bytes(f"/golden-datasets/{name}")
                    except Exception as exc:
                        ui.notify(f"Could not fetch golden dataset: {exc}", type="negative")
                        return
                budget = {
                    "max_rpm": int(rpm_input.value),
                    "max_tpm": int(tpm_input.value),
                    "max_tpd": int(tpd_input.value),
                    "max_context_tokens": int(ctx_input.value),
                    "max_concurrency": int(conc_input.value),
                    "on_budget_exceeded": policy_select.value,
                }
                eval_config = {
                    "graders": {
                        "enable_semantic": bool(semantic_check.value),
                        "enable_judge": bool(judge_check.value),
                    },
                    "judge_model": (judge_model_input.value or None),
                }
                try:
                    result = await api_call(
                        "POST",
                        "/runs",
                        data={
                            "name": name_input.value or name,
                            "agent_endpoint": endpoint_input.value,
                            "budget": json.dumps(budget),
                            "eval_config": json.dumps(eval_config),
                            "autostart": "true",
                        },
                        files={"file": (name, raw, "application/octet-stream")},
                    )
                except Exception as exc:
                    ui.notify(f"Failed to start run: {exc}", type="negative")
                    return
                ui.notify(f"Started run {result['run_id']}", type="positive")
                ui.navigate.to(f"/runs/{result['run_id']}")

            ui.button("Start Run", on_click=start_run, icon="play_arrow").props("color=primary")

        with ui.card().classes("w-full"):
            ui.label("Runs").classes("text-xl font-semibold")
            runs_table = ui.table(
                rows=[],
                columns=[
                    {"name": "id", "label": "Run", "field": "id", "align": "left"},
                    {"name": "name", "label": "Name", "field": "name", "align": "left"},
                    {"name": "status", "label": "Status", "field": "status", "align": "left"},
                    {"name": "progress", "label": "Cases", "field": "progress", "align": "left"},
                    {"name": "pass_rate", "label": "Pass rate", "field": "pass_rate", "align": "left"},
                    {"name": "tokens", "label": "Tokens", "field": "tokens", "align": "left"},
                    {"name": "actions", "label": "", "field": "id", "align": "right"},
                ],
                row_key="id",
            ).classes("w-full")
            runs_table.add_slot(
                "body-cell-id",
                '<q-td :props="props"><a :href="`/runs/${props.value}`" '
                'class="text-primary underline">{{ props.value }}</a></q-td>',
            )
            runs_table.add_slot(
                "body-cell-actions",
                '<q-td :props="props"><q-btn dense flat size="sm" label="Open" '
                ':href="`/runs/${props.value}`" /></q-td>',
            )

            async def refresh_runs() -> None:
                try:
                    runs = await api_call("GET", "/runs")
                except Exception:
                    return
                runs_table.rows = [
                    {
                        "id": run["id"],
                        "name": run["name"],
                        "status": run["status"],
                        "progress": f"{run['completed_cases']}/{run['total_cases']}",
                        "pass_rate": _metric_text(run.get("pass_rate")),
                        "tokens": run.get("tokens_used", 0),
                    }
                    for run in runs
                ]
                runs_table.update()

            await refresh_runs()
            ui.timer(2.0, refresh_runs)


# -------------------------------------------------------------- run detail
@ui.page("/runs/{run_id}", response_timeout=60)
async def run_detail_page(run_id: str) -> None:
    _shell()
    state: dict[str, Any] = {"fingerprint": None}

    async def act(action: str) -> None:
        try:
            await api_call("POST", f"/runs/{run_id}/{action}")
            ui.notify(f"Run {action} requested", type="positive")
        except Exception as exc:
            ui.notify(f"{action} failed: {exc}", type="negative")
        await refresh()

    async def replay_failed() -> None:
        try:
            result = await api_call("POST", f"/runs/{run_id}/replay-failed")
        except Exception as exc:
            ui.notify(f"Replay failed: {exc}", type="negative")
            return
        ui.notify(f"Replay started: {result['run_id']}", type="positive")
        ui.navigate.to(f"/runs/{result['run_id']}")

    with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-4"):
        with ui.row().classes("items-center gap-4"):
            title_label = ui.label("Run").classes("text-2xl font-semibold")
            status_box = ui.row().classes("items-center")
            ui.link("← Back to runs", "/").classes("ml-auto text-primary")

        with ui.row().classes("gap-4"):
            with ui.card():
                ui.label("Pass rate").classes("text-xs uppercase text-gray-500")
                pass_label = ui.label("—").classes("text-2xl font-semibold")
            with ui.card():
                ui.label("Cases").classes("text-xs uppercase text-gray-500")
                cases_label = ui.label("—").classes("text-2xl font-semibold")
            with ui.card():
                ui.label("Tokens").classes("text-xs uppercase text-gray-500")
                tokens_label = ui.label("—").classes("text-2xl font-semibold")

        with ui.card().classes("w-full"):
            ui.label("Live budget").classes("text-lg font-semibold")
            rpm_label = ui.label("RPM")
            rpm_bar = ui.linear_progress(value=0, show_value=False, color="blue")
            tpm_label = ui.label("TPM")
            tpm_bar = ui.linear_progress(value=0, show_value=False, color="teal")
            tpd_label = ui.label("TPD")
            tpd_bar = ui.linear_progress(value=0, show_value=False, color="orange")
            paused_label = ui.label("").classes("text-amber-700 text-sm")

        with ui.row().classes("gap-2"):
            pause_btn = ui.button("Pause", icon="pause", on_click=lambda: act("pause"))
            resume_btn = ui.button("Resume", icon="play_arrow", on_click=lambda: act("resume"))
            cancel_btn = ui.button("Cancel", icon="stop", on_click=lambda: act("cancel"))
            replay_btn = ui.button("Replay failed", icon="replay", on_click=replay_failed)
            pause_btn.props("color=amber")
            resume_btn.props("color=positive")
            cancel_btn.props("color=negative")
            replay_btn.props("color=primary outline")

        ui.label("Cases").classes("text-xl font-semibold mt-2")
        case_box = ui.column().classes("w-full gap-2")

    def render_cases(cases: list[dict[str, Any]]) -> None:
        case_box.clear()
        with case_box:
            if not cases:
                ui.label("No cases yet.").classes("text-gray-500")
                return
            for case in cases:
                status = case["status"]
                header = f"{case['case_id']} · {status}"
                if case.get("latency_ms"):
                    header += f" · {case['latency_ms']:.0f} ms"
                expansion = ui.expansion(header).classes("w-full")
                with expansion:
                    with ui.row().classes("gap-2 items-center"):
                        _status_badge(status)
                        if case.get("domain"):
                            ui.badge(case["domain"], color="blue-grey").props("outline")
                        ui.label(
                            f"tokens: {case.get('input_tokens', 0)} in / "
                            f"{case.get('output_tokens', 0)} out"
                        ).classes("text-sm text-gray-600")
                        link = tempo_url(case.get("trace_id"))
                        if link:
                            ui.link("Tempo trace in Grafana ↗", link, new_tab=True).classes("text-sm")
                    if case.get("error"):
                        ui.label(f"Error: {case['error']}").classes("text-red-700 text-sm")
                    if case.get("grades"):
                        with ui.row().classes("gap-2 flex-wrap"):
                            for grade in case["grades"]:
                                passed = grade.get("passed")
                                color = (
                                    "green"
                                    if passed is True
                                    else "red"
                                    if passed is False
                                    else "grey"
                                )
                                score = grade.get("score")
                                text = grade["name"]
                                if score is not None:
                                    text += f"={score:.3f}"
                                ui.badge(text, color=color).tooltip(grade.get("detail", ""))
                    if case.get("output"):
                        ui.label("Output").classes("text-xs uppercase text-gray-500 mt-2")
                        ui.label(case["output"]).classes(
                            "whitespace-pre-wrap text-sm bg-gray-50 p-2 rounded w-full"
                        )
                    if case.get("critique"):
                        ui.label("Judge critique").classes("text-xs uppercase text-gray-500")
                        ui.label(case["critique"]).classes("text-sm whitespace-pre-wrap")
                    with ui.row().classes("gap-4 w-full"):
                        with ui.column().classes("flex-1"):
                            ui.label("Tool calls").classes("text-xs uppercase text-gray-500")
                            if case.get("tool_calls"):
                                ui.code(json.dumps(case["tool_calls"], indent=2), language="json")
                            else:
                                ui.label("none").classes("text-sm text-gray-500")
                            ui.label("Citations").classes("text-xs uppercase text-gray-500")
                            ui.label(", ".join(case.get("citations") or []) or "none").classes(
                                "text-sm"
                            )
                        with ui.column().classes("flex-1"):
                            ui.label("Retrieved contexts").classes("text-xs uppercase text-gray-500")
                            contexts = case.get("retrieved_contexts") or []
                            if not contexts:
                                ui.label("none").classes("text-sm text-gray-500")
                            for idx, context in enumerate(contexts[:4]):
                                with ui.expansion(f"context {idx + 1}").classes("w-full"):
                                    ui.label(context).classes(
                                        "whitespace-pre-wrap text-xs font-mono"
                                    )

    async def refresh() -> None:
        try:
            run = await api_call("GET", f"/runs/{run_id}")
            cases = await api_call("GET", f"/runs/{run_id}/cases")
            budget = await api_call("GET", f"/runs/{run_id}/budget")
        except Exception as exc:
            title_label.set_text(f"Run {run_id} (API error: {exc})")
            return
        title_label.set_text(f"{run['name']} · {run['id']}")
        status_box.clear()
        with status_box:
            _status_badge(run["status"])
        pass_label.set_text(_metric_text(run.get("pass_rate")))
        cases_label.set_text(
            f"{run['completed_cases']}/{run['total_cases']} "
            f"(✓{run.get('passed_cases', 0)} ✗{run.get('failed_cases', 0)})"
        )
        tokens_label.set_text(str(run.get("tokens_used", 0)))
        rpm_bar.set_value(min(1.0, budget["rpm_used"] / max(1, budget["rpm_limit"])))
        rpm_label.set_text(f"RPM {budget['rpm_used']:.0f} / {budget['rpm_limit']}")
        tpm_bar.set_value(min(1.0, budget["tpm_used"] / max(1, budget["tpm_limit"])))
        tpm_label.set_text(f"TPM {budget['tpm_used']:.0f} / {budget['tpm_limit']}")
        tpd_bar.set_value(min(1.0, budget["tpd_used"] / max(1, budget["tpd_limit"])))
        tpd_label.set_text(f"TPD {budget['tpd_used']} / {budget['tpd_limit']}")
        paused_label.set_text(
            f"Paused/stopped: {run['paused_reason']}" if run.get("paused_reason") else ""
        )
        status = run["status"]
        pause_btn.set_visibility(status == "running")
        resume_btn.set_visibility(status == "paused")
        cancel_btn.set_visibility(status in {"running", "paused", "queued"})
        has_failed = any(
            case["status"] in {"failed", "error", "context_overflow"} for case in cases
        )
        replay_btn.set_visibility(has_failed and status in {"completed", "paused", "failed", "cancelled"})

        fingerprint = tuple((case["case_id"], case["status"], case.get("error")) for case in cases)
        if fingerprint != state["fingerprint"]:
            state["fingerprint"] = fingerprint
            render_cases(cases)

    await refresh()
    ui.timer(2.0, refresh)


# ------------------------------------------------------------------ compare
@ui.page("/compare", response_timeout=60)
async def compare_page() -> None:
    _shell()
    with ui.column().classes("w-full max-w-7xl mx-auto p-4 gap-4"):
        ui.label("Run Comparison").classes("text-2xl font-semibold")
        with ui.row().classes("gap-4 items-end"):
            baseline_select = ui.select({}, label="Baseline run", with_input=True).classes("w-80")
            candidate_select = ui.select({}, label="Candidate run", with_input=True).classes("w-80")
            ui.button("Compare", icon="compare_arrows", on_click=lambda: compare())
        result_box = ui.column().classes("w-full")

    async def load_runs() -> None:
        try:
            runs = await api_call("GET", "/runs")
        except Exception as exc:
            ui.notify(f"API error: {exc}", type="negative")
            return
        options = {
            run["id"]: f"{run['name']} · {run['status']} · {run['pass_rate']}" for run in runs
        }
        baseline_select.options = options
        candidate_select.options = options
        baseline_select.update()
        candidate_select.update()
        ids = [run["id"] for run in runs]
        if len(ids) >= 2:
            if not baseline_select.value:
                baseline_select.value = ids[1]
            if not candidate_select.value:
                candidate_select.value = ids[0]
            await compare()
        elif len(ids) == 1:
            baseline_select.value = candidate_select.value = ids[0]
        else:
            ui.notify("No runs yet", type="info")

    async def compare() -> None:
        baseline, candidate = baseline_select.value, candidate_select.value
        if not baseline or not candidate:
            ui.notify("Pick both a baseline and a candidate", type="warning")
            return
        if baseline == candidate:
            ui.notify("Pick two different runs", type="warning")
            return
        try:
            comparison = await api_call(
                "GET", "/compare", params={"baseline": baseline, "candidate": candidate}
            )
        except Exception as exc:
            ui.notify(f"Compare failed: {exc}", type="negative")
            return
        result_box.clear()
        with result_box:
            ui.label(f"{comparison['baseline_run']}  →  {comparison['candidate_run']}").classes(
                "text-sm text-gray-600"
            )
            columns = [
                {"name": "metric", "label": "Metric", "field": "metric", "align": "left"},
                {"name": "baseline", "label": "Baseline", "field": "baseline", "align": "right"},
                {"name": "candidate", "label": "Candidate", "field": "candidate", "align": "right"},
                {"name": "delta", "label": "Δ", "field": "delta", "align": "right"},
            ]
            rows = [
                {
                    "metric": row["metric"],
                    "baseline": _metric_text(row.get("baseline"), 4),
                    "candidate": _metric_text(row.get("candidate"), 4),
                    "delta": _metric_text(row.get("delta"), 4),
                }
                for row in comparison["rows"]
            ]
            ui.table(rows=rows, columns=columns).classes("w-full")

    await load_runs()


def main() -> None:  # pragma: no cover
    ui.run(
        host="0.0.0.0",
        port=8080,
        title="Eval & Observability Harness",
        show=False,
        reload=False,
    )


if __name__ == "__main__":
    main()

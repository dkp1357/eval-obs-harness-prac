"""Tool implementations bound per profile (search_kb + SRE diagnostics)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from eval_obs_harness.telemetry import Telemetry

from .rag import HybridRetriever


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)


TOOL_SPECS: dict[str, ToolSpec] = {
    "search_kb": ToolSpec(
        name="search_kb",
        description="Hybrid BM25 + dense retrieval over the domain knowledge base.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "domain": {"type": "string"},
                "top_k": {"type": "integer"},
            },
            "required": ["query"],
        },
    ),
    "fetch_service_logs": ToolSpec(
        name="fetch_service_logs",
        description="Fetch recent log lines for a service from the demo telemetry fixture.",
        parameters={
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "lines": {"type": "integer"},
            },
            "required": ["service"],
        },
    ),
    "check_deploy_status": ToolSpec(
        name="check_deploy_status",
        description="Check the current deploy version, status and commit for a service.",
        parameters={
            "type": "object",
            "properties": {"service": {"type": "string"}},
            "required": ["service"],
        },
    ),
}


class ToolError(RuntimeError):
    pass


@dataclass
class ToolRuntime:
    retriever: HybridRetriever
    services: dict[str, dict[str, Any]]
    telemetry: Telemetry | None = None

    def known_services(self) -> list[str]:
        return sorted(self.services)


def load_services(path: Path) -> dict[str, dict[str, Any]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    services = payload.get("services") or {}
    if not isinstance(services, dict):
        raise ValueError(f"invalid services fixture: {path}")
    return services


def _require_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"argument {key!r} must be a non-empty string")
    return value


async def execute_tool(
    runtime: ToolRuntime,
    name: str,
    args: dict[str, Any],
    *,
    default_domain: str,
) -> dict[str, Any]:
    if name == "search_kb":
        query = _require_str(args, "query")
        domain = str(args.get("domain") or default_domain)
        top_k = int(args.get("top_k") or 4)
        results = await runtime.retriever.search(query, domain, top_k=top_k)
        return {"domain": domain, "results": [r.public() for r in results]}

    if name == "fetch_service_logs":
        service = _require_str(args, "service")
        entry = runtime.services.get(service)
        if entry is None:
            raise ToolError(f"unknown service {service!r}")
        limit = int(args.get("lines") or 20)
        logs = list(entry.get("logs") or [])[:limit]
        return {
            "service": service,
            "status": (entry.get("deploy") or {}).get("status", "unknown"),
            "lines": logs,
        }

    if name == "check_deploy_status":
        service = _require_str(args, "service")
        entry = runtime.services.get(service)
        if entry is None:
            raise ToolError(f"unknown service {service!r}")
        deploy = entry.get("deploy") or {}
        return {"service": service, **deploy}

    raise ToolError(f"unknown tool {name!r}")

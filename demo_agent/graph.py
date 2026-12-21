"""LangGraph loop for the demo agent (with a dependency-free fallback).

Nodes: ``plan -> tools -> generate -> validate`` with one citation-repair retry.
Every stage runs inside the inbound W3C trace, so Tempo shows the full
``eval_case -> agent_invoke -> search_kb -> embed_query -> bm25_search ->
rrf_merge -> tool_call -> llm_generate`` waterfall.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, TypedDict, cast

from eval_obs_harness.budget import estimate_tokens
from eval_obs_harness.contracts import AgentRequest, AgentResponse, ToolCall, Usage
from eval_obs_harness.llm import LLMClient, LLMError, extract_json
from eval_obs_harness.telemetry import Telemetry

from .profiles import Profile, Profiles
from .rag import HybridRetriever, query_coverage, tokenize
from .tools import TOOL_SPECS, ToolError, ToolRuntime, execute_tool

LOG = logging.getLogger(__name__)

SERVICE_RE = re.compile(r"([a-z0-9]+(?:-[a-z0-9]+)*-(?:service|api|cache|worker|db))", re.I)
LOG_HINT_RE = re.compile(
    r"\b(logs?|errors?|502|500|503|crash(?:ed|ing)?|oom|latency|p99|timeout|exception|symptom)\b",
    re.I,
)
DEPLOY_HINT_RE = re.compile(
    r"\b(deploy(?:ed|ment)?|rollout|release|version|rollback|revision|restart)\b", re.I
)
REFUSAL_COVERAGE = 0.45
NOTABLE_RE = re.compile(
    r"error|warn|oomkilled|evicted|502|503|timeout|refused|exhausted|degraded|failed",
    re.I,
)
REFUSAL_TEXT = (
    "I could not find information about that in the documentation, so I cannot answer "
    "it reliably. Please provide the service name or a more specific error."
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class AgentState(TypedDict, total=False):
    request: dict[str, Any]
    profile: str
    domain: str
    tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    retrieved: list[dict[str, Any]]
    answer: str
    citations: list[str]
    attempts: int
    invalid_citations: bool
    input_tokens: int
    output_tokens: int
    refusal: bool


def _sentences(text: str, *, drop_first: bool = True) -> list[str]:
    body = text.split("\n", 1)[1] if drop_first and "\n" in text else text
    out: list[str] = []
    for raw in _SENTENCE_RE.split(body):
        sentence = raw.strip()
        if len(sentence) <= 20 or len(sentence.split()) < 5:
            continue
        if sentence.count(";") >= 2:  # keyword dumps, not prose
            continue
        out.append(sentence)
    return out


_ANSWER_MARKER_RE = re.compile(r"\b(?:ANSWER|SOLUTION|RESOLUTION)\b\s*[:\-]?\s*")
_SECTION_BREAK_RE = re.compile(
    r"\b(?:QUESTION|CAUSE|TECHNOTE|PROBLEM|SYMPTOM|ABSTRACT|DETAIL|WORKAROUND|FIX)\b"
)


def _extract_answer_section(text: str) -> str:
    """Extract the prose after an uppercased IBM technote ANSWER marker, if any."""
    match = _ANSWER_MARKER_RE.search(text)
    if not match:
        return text
    tail = text[match.end() :]
    cut = _SECTION_BREAK_RE.search(tail, pos=20)
    if cut:
        tail = tail[: cut.start()]
    return tail.strip() if len(tail.strip()) > 40 else text


def _pick_sentences(
    query: str, text: str, count: int = 2, *, drop_first: bool = True
) -> str:
    sentences = _sentences(text, drop_first=drop_first)
    if not sentences:
        return text.strip()[:400]
    query_tokens = set(tokenize(query))
    scored = [
        (len(query_tokens & set(tokenize(sentence))), idx, sentence)
        for idx, sentence in enumerate(sentences)
    ]
    best = sorted(scored, key=lambda item: (-item[0], item[1]))[:count]
    ordered = [item[2] for item in sorted(best, key=lambda item: item[1])]
    return " ".join(ordered)[:700]


class DemoAgent:
    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        runtime: ToolRuntime,
        profiles: Profiles,
        llm: LLMClient,
        telemetry: Telemetry,
        fake_llm: bool,
        default_top_k: int = 4,
    ) -> None:
        self.retriever = retriever
        self.runtime = runtime
        self.profiles = profiles
        self.llm = llm
        self.telemetry = telemetry
        self.fake_llm = fake_llm
        self.default_top_k = default_top_k
        self._graph = self._build_graph()

    # --------------------------------------------------------------- wiring
    def _build_graph(self) -> Any:
        try:
            from langgraph.graph import END, START, StateGraph
        except Exception:
            LOG.info("langgraph unavailable; using sequential loop")
            return None
        builder = StateGraph(AgentState)
        builder.add_node("plan", self._plan)
        builder.add_node("tools", self._tools)
        builder.add_node("generate", self._generate)
        builder.add_node("validate", self._validate)
        builder.add_edge(START, "plan")
        builder.add_edge("plan", "tools")
        builder.add_edge("tools", "generate")
        builder.add_edge("generate", "validate")
        builder.add_conditional_edges(
            "validate",
            lambda state: "retry" if state.get("invalid_citations") else "done",
            {"retry": "generate", "done": END},
        )
        return builder.compile()

    async def run(self, request: AgentRequest) -> AgentResponse:
        profile_name, profile = self.profiles.get(request.domain)
        state: AgentState = {
            "request": request.model_dump(),
            "profile": profile_name,
            "domain": profile.domain,
            "tool_calls": [],
            "tool_results": [],
            "retrieved": [],
            "answer": "",
            "citations": [],
            "attempts": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        final: dict[str, Any]
        if self._graph is not None:
            final = await self._graph.ainvoke(state)
        else:
            working: AgentState = state.copy()
            for node in (self._plan, self._tools):
                working.update(cast(AgentState, await node(working)))
            for _ in range(3):
                working.update(cast(AgentState, await self._generate(working)))
                working.update(cast(AgentState, await self._validate(working)))
                if not working.get("invalid_citations"):
                    break
            final = dict(working)

        retrieved = final.get("retrieved") or []
        return AgentResponse(
            output=final.get("answer") or REFUSAL_TEXT,
            tool_calls=[ToolCall.model_validate(call) for call in final.get("tool_calls") or []],
            retrieved_contexts=[f"[{item['doc_id']}] {item['text']}" for item in retrieved],
            citations=list(dict.fromkeys(final.get("citations") or [])),
            usage=Usage(
                input_tokens=int(final.get("input_tokens") or 0),
                output_tokens=int(final.get("output_tokens") or 0),
            ),
        )

    # ----------------------------------------------------------------- nodes
    async def _plan(self, state: AgentState) -> dict[str, Any]:
        request = state["request"]
        profile = self.profiles.profiles[state["profile"]]
        calls: list[dict[str, Any]] = []
        if not self.fake_llm:
            try:
                calls = await self._llm_plan(request["input"], profile)
            except (LLMError, ValueError, KeyError) as exc:
                LOG.warning("LLM planning failed, using rules: %s", exc)
        if not calls:
            calls = self._rule_plan(request["input"], profile)
        allowed = set(profile.tools)
        calls = [call for call in calls if call["name"] in allowed]
        return {"tool_calls": calls}

    def _rule_plan(self, text: str, profile: Profile) -> list[dict[str, Any]]:
        top_k = profile.top_k or self.default_top_k
        calls: list[dict[str, Any]] = [
            {
                "name": "search_kb",
                "args": {"query": text, "domain": profile.domain, "top_k": top_k},
            }
        ]
        if profile.domain != "sre":
            return calls
        service = self._extract_service(text)
        if service is None:
            return calls
        if LOG_HINT_RE.search(text):
            calls.append({"name": "fetch_service_logs", "args": {"service": service}})
        if DEPLOY_HINT_RE.search(text):
            calls.append({"name": "check_deploy_status", "args": {"service": service}})
        return calls

    def _extract_service(self, text: str) -> str | None:
        lowered = text.lower()
        for name in self.runtime.known_services():
            if name.lower() in lowered:
                return name
        match = SERVICE_RE.search(text)
        return match.group(1).lower() if match else None

    async def _llm_plan(self, text: str, profile: Profile) -> list[dict[str, Any]]:
        tool_docs = [
            TOOL_SPECS[name].model_dump() for name in profile.tools if name in TOOL_SPECS
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "You plan tool calls for an agent. Return ONLY JSON: "
                    '{"tool_calls": [{"name": "...", "args": {...}}]}. '
                    "Use only the provided tools. Prefer search_kb first."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"question": text, "domain": profile.domain, "tools": tool_docs}
                ),
            },
        ]
        result = await self.llm.chat(messages, temperature=0.0, json_mode=True, max_tokens=512)
        payload = extract_json(result.content)
        calls = payload.get("tool_calls") or []
        if not isinstance(calls, list):
            raise ValueError("tool_calls must be a list")
        parsed: list[dict[str, Any]] = []
        for call in calls:
            if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                continue
            args = call.get("args") or {}
            if not isinstance(args, dict):
                continue
            parsed.append({"name": call["name"], "args": args})
        return parsed

    async def _tools(self, state: AgentState) -> dict[str, Any]:
        profile = self.profiles.profiles[state["profile"]]
        recorded: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        retrieved: list[dict[str, Any]] = []
        for call in state.get("tool_calls") or []:
            name, args = call["name"], dict(call.get("args") or {})
            with self.telemetry.span(
                "tool_call", {"tool_name": name, "domain": profile.domain}
            ):
                try:
                    payload = await execute_tool(
                        self.runtime, name, args, default_domain=profile.domain
                    )
                except (ToolError, ValueError, TypeError) as exc:
                    recorded.append({"name": name, "args": args, "error": str(exc)})
                    results.append({"tool": name, "error": str(exc)})
                    continue
            recorded.append({"name": name, "args": args})
            results.append({"tool": name, "result": payload})
            if name == "search_kb":
                retrieved.extend(payload.get("results") or [])
        return {"tool_calls": recorded, "tool_results": results, "retrieved": retrieved}

    async def _generate(self, state: AgentState) -> dict[str, Any]:
        attempts = int(state.get("attempts") or 0) + 1
        request = state["request"]
        profile = self.profiles.profiles[state["profile"]]
        retrieved = state.get("retrieved") or []
        if self.fake_llm:
            answer, citations, refusal = self._extractive(state, profile)
            context_tokens = sum(estimate_tokens(item["text"]) for item in retrieved)
            return {
                "answer": answer,
                "citations": citations,
                "attempts": attempts,
                "refusal": refusal,
                "input_tokens": int(state.get("input_tokens") or 0)
                + estimate_tokens(request["input"])
                + context_tokens,
                "output_tokens": int(state.get("output_tokens") or 0)
                + estimate_tokens(answer),
            }
        try:
            answer, citations, usage = await self._llm_generate(state, profile, retrieved)
        except (LLMError, ValueError, KeyError) as exc:
            LOG.warning("LLM generation failed, using extractive fallback: %s", exc)
            answer, citations, refusal = self._extractive(state, profile)
            return {
                "answer": answer,
                "citations": citations,
                "attempts": attempts,
                "refusal": refusal,
            }
        return {
            "answer": answer,
            "citations": citations,
            "attempts": attempts,
            "invalid_citations": False,
            "input_tokens": int(state.get("input_tokens") or 0) + usage[0],
            "output_tokens": int(state.get("output_tokens") or 0) + usage[1],
        }

    async def _llm_generate(
        self, state: AgentState, profile: Profile, retrieved: list[dict[str, Any]]
    ) -> tuple[str, list[str], tuple[int, int]]:
        request = state["request"]
        allowed = list(dict.fromkeys(item["doc_id"] for item in retrieved))
        evidence = "\n\n".join(
            f"[{item['doc_id']}] {item['text']}" for item in retrieved[:6]
        ) or "(none)"
        tool_output = json.dumps(state.get("tool_results") or [], default=str)[:4000]
        repair = ""
        if state.get("invalid_citations"):
            repair = (
                f"\nYour previous citations were invalid. Use ONLY these doc ids: {allowed}."
            )
        messages = [
            {"role": "system", "content": profile.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Question:\n{request['input']}\n\n"
                    f"Tool output:\n{tool_output}\n\n"
                    f"Retrieved documentation:\n{evidence}\n\n"
                    'Return ONLY JSON: {"answer": "...", "citations": ["doc_id"]}. '
                    "If the documentation does not contain the answer, set answer to a "
                    "refusal and citations to []."
                    f"{repair}"
                ),
            },
        ]
        with self.telemetry.span("llm_generate", {"model": self.llm.model}):
            result = await self.llm.chat(
                messages,
                temperature=profile.temperature,
                json_mode=True,
                max_tokens=700,
            )
        payload = extract_json(result.content)
        answer = str(payload.get("answer") or "").strip()
        citations = [c for c in payload.get("citations") or [] if isinstance(c, str)]
        if not answer:
            raise ValueError("empty answer")
        return answer, citations, (result.input_tokens, result.output_tokens)

    def _extractive(
        self, state: AgentState, profile: Profile
    ) -> tuple[str, list[str], bool]:
        request = state["request"]
        query = request["input"]
        retrieved = state.get("retrieved") or []
        top = retrieved[0] if retrieved else None
        coverage = query_coverage(query, top["text"]) if top else 0.0
        citations = [top["doc_id"]] if top else []

        if profile.domain == "sre":
            answer, used_tools = self._sre_answer(query, retrieved, state.get("tool_results") or [])
            if used_tools:
                return answer, citations, False
            if coverage < REFUSAL_COVERAGE:
                return REFUSAL_TEXT, [], True
            return answer, citations, False

        if not top:
            return REFUSAL_TEXT, [], True
        doc_chunks = self.retriever.chunks_for_doc(top["doc_id"])
        doc_text = "\n".join(chunk.text for chunk in doc_chunks)
        doc_coverage = query_coverage(query, doc_text)
        query_tokens = set(tokenize(query))
        matched = len(query_tokens & set(tokenize(doc_text)))
        has_marker = any(_extract_answer_section(chunk.text) != chunk.text for chunk in doc_chunks)
        # A single shared word ("France" in an acknowledgement paragraph) is
        # not enough evidence to answer; require broad query coverage or a
        # structured answer section.
        if not has_marker and (
            doc_coverage < REFUSAL_COVERAGE or matched < min(2, len(query_tokens))
        ):
            return REFUSAL_TEXT, [], True
        # Prefer the answer-bearing section from any chunk of the winning doc.
        best_section, best_key, best_marker = top["text"], (-1, -1), False
        for chunk in doc_chunks:
            section = _extract_answer_section(chunk.text)
            section_marker = section != chunk.text
            overlap = len(query_tokens & set(tokenize(section)))
            key = (1 if section_marker else 0, overlap)
            if key > best_key:
                best_section, best_key, best_marker = section, key, section_marker
        if best_marker:
            answer = " ".join(best_section.split())[:1800]
        else:
            answer = _pick_sentences(query, best_section, count=3, drop_first=False)
        return answer, citations, False

    def _sre_answer(
        self, query: str, retrieved: list[dict[str, Any]], results: list[dict[str, Any]]
    ) -> tuple[str, bool]:
        facts: list[str] = []
        service: str | None = None
        for item in results:
            payload = item.get("result") or {}
            if payload.get("service"):
                service = payload["service"]
            if "lines" in payload:
                notable = [line for line in payload["lines"] if NOTABLE_RE.search(line)]
                facts.extend(notable[:3])
            if "version" in payload:
                facts.append(
                    f"{payload.get('service')} deploy status is {payload.get('status')}, "
                    f"version {payload.get('version')} (commit {payload.get('commit')}), "
                    f"deployed at {payload.get('deployed_at')}."
                )
        kb_sentence = _pick_sentences(query, retrieved[0]["text"], count=1) if retrieved else ""
        if facts:
            prefix = f"{service}: " if service else ""
            answer = prefix + " ".join(dict.fromkeys(facts))
            if kb_sentence:
                answer = f"{answer} {kb_sentence}"
            return answer[:900], True
        if kb_sentence and query_coverage(query, retrieved[0]["text"]) >= REFUSAL_COVERAGE:
            return kb_sentence, True
        return REFUSAL_TEXT, False

    async def _validate(self, state: AgentState) -> dict[str, Any]:
        allowed = list(dict.fromkeys(item["doc_id"] for item in state.get("retrieved") or []))
        proposed = state.get("citations") or []
        valid = [c for c in dict.fromkeys(proposed) if c in allowed]
        attempts = int(state.get("attempts") or 0)
        if proposed and not valid and not self.fake_llm and attempts < 2:
            return {"citations": [], "invalid_citations": True}
        if not valid and allowed and not state.get("refusal"):
            valid = [allowed[0]]
        return {"citations": valid, "invalid_citations": False}

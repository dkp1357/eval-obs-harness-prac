"""Multi-tier grading: deterministic, semantic, and LLM-as-a-Judge."""

from __future__ import annotations

import logging
import math
import os
import re
import zlib
from collections import Counter
from itertools import pairwise

import numpy as np

from .contracts import (
    AgentResponse,
    DatasetCase,
    GraderConfig,
    GradeReport,
    GradeResult,
    JudgeVerdict,
)
from .llm import LLMClient, LLMError, extract_json

LOG = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9_]+")
_PUNCT_RE = re.compile(r"[^\w\s]")

REFUSAL_PATTERNS = [
    r"\bi (?:do not|don't) (?:know|have (?:enough|any)? ?(?:information|details)?)",
    r"\bnot (?:enough|sufficient) information\b",
    r"\bcannot (?:answer|determine|find|locate|confirm)\b",
    r"\bcan't (?:answer|determine|find|locate|confirm)\b",
    r"\bunable to (?:answer|determine|find|locate|confirm)\b",
    r"\bno (?:relevant|matching|applicable) (?:information|documentation|context|results)\b",
    r"\bnot (?:available|mentioned|covered|specified|documented) (?:in|by)\b",
    r"\boutside (?:the|my) (?:knowledge|scope|documentation)\b",
    r"\bdoes not (?:contain|mention|provide|cover)\b",
    r"\bi (?:could not|couldn't) find\b",
    r"\bno information\b",
]
_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)


def normalize(text: str) -> str:
    return " ".join(_PUNCT_RE.sub(" ", text.lower()).split())


def token_f1(reference: str, candidate: str) -> float:
    ref_tokens = Counter(_WORD_RE.findall(reference.lower()))
    cand_tokens = Counter(_WORD_RE.findall(candidate.lower()))
    if not ref_tokens or not cand_tokens:
        return 0.0
    overlap = sum((ref_tokens & cand_tokens).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(cand_tokens.values())
    recall = overlap / sum(ref_tokens.values())
    return 2 * precision * recall / (precision + recall)


def detect_refusal(text: str) -> str | None:
    match = _REFUSAL_RE.search(text or "")
    return match.group(0) if match else None


def _args_match(expected: dict, actual: dict, mode: str) -> tuple[bool, str]:
    if mode == "exact":
        ok = expected == actual
        return ok, "" if ok else f"expected {expected} got {actual}"
    missing = {k: v for k, v in expected.items() if actual.get(k) != v}
    return (not missing), "" if not missing else f"mismatched keys: {sorted(missing)}"


class HashingEmbedder:
    """Dependency-free deterministic embedder used when no model is installed."""

    name = "hashing-512"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = _WORD_RE.findall((text or "").lower())
            grams = tokens + [f"{a}_{b}" for a, b in pairwise(tokens)]
            for gram in grams:
                bucket = zlib.crc32(gram.encode("utf-8")) % self.dim
                vectors[row, bucket] += 1.0
            norm = float(np.linalg.norm(vectors[row]))
            if norm:
                vectors[row] /= norm
        return vectors


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # lazy, optional

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vectors, dtype=np.float32)


_EMBEDDER: HashingEmbedder | SentenceTransformerEmbedder | None = None


def get_embedder() -> HashingEmbedder | SentenceTransformerEmbedder:
    global _EMBEDDER
    if _EMBEDDER is not None:
        return _EMBEDDER
    choice = os.environ.get("HARNESS_EMBEDDER", "auto").lower()
    if choice in {"auto", "sentence-transformers", "st"}:
        try:
            _EMBEDDER = SentenceTransformerEmbedder(
                os.environ.get("HARNESS_EMBEDDER_MODEL", "all-MiniLM-L6-v2")
            )
            return _EMBEDDER
        except Exception:
            if choice != "auto":
                LOG.warning("sentence-transformers unavailable; using hashing embedder")
    _EMBEDDER = HashingEmbedder()
    return _EMBEDDER


def cosine_similarity(a: str, b: str, embedder: object | None = None) -> float:
    if not a.strip() or not b.strip():
        return 0.0
    emb = embedder or get_embedder()
    vectors = emb.embed([a, b])  # type: ignore[attr-defined]
    denom = float(np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1]))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vectors[0], vectors[1]) / denom)


JUDGE_SYSTEM_PROMPT = """You are a strict evaluation judge for a retrieval-augmented AI agent.
Score the agent answer against the provided evidence and reference. Return ONLY JSON:
{"faithfulness": 0.0-1.0, "relevance": 0.0-1.0, "groundedness": 0.0-1.0, "critique": "<=2 sentences"}
faithfulness = every claim is supported by retrieved context or tool output.
relevance = the answer actually addresses the question.
groundedness = citations/claims map to retrieved evidence (penalize invented sources).
"""


def build_judge_prompt(case: DatasetCase, response: AgentResponse) -> list[dict[str, str]]:
    evidence = "\n\n".join(response.retrieved_contexts[:6]) or "(none)"
    tools = "\n".join(f"{t.name}({t.args})" for t in response.tool_calls) or "(none)"
    user = f"""QUESTION:
{case.input}

REFERENCE ANSWER (may be absent):
{case.expected_output or "(none)"}

REFERENCE CONTEXT (may be absent):
{case.reference_context or "(none)"}

AGENT ANSWER:
{response.output}

AGENT TOOL CALLS:
{tools}

RETRIEVED CONTEXT:
{evidence}

CITATIONS: {response.citations}
"""
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


async def judge_case(
    case: DatasetCase, response: AgentResponse, client: LLMClient, model: str | None = None
) -> JudgeVerdict:
    result = await client.chat(
        build_judge_prompt(case, response), model=model, temperature=0.0, json_mode=True
    )
    try:
        payload = extract_json(result.content)
    except (LLMError, ValueError) as exc:
        raise LLMError(f"judge returned unparseable output: {result.content[:300]}") from exc
    return JudgeVerdict.model_validate(payload)


class Grader:
    def __init__(
        self,
        config: GraderConfig | None = None,
        judge_client: LLMClient | None = None,
        judge_model: str | None = None,
        embedder: object | None = None,
    ) -> None:
        self.config = config or GraderConfig()
        self.judge_client = judge_client
        self.judge_model = judge_model
        self.embedder = embedder

    def deterministic(self, case: DatasetCase, response: AgentResponse) -> list[GradeResult]:
        results: list[GradeResult] = []
        cfg = self.config

        if case.expected_tool is not None:
            names = [call.name for call in response.tool_calls]
            passed = case.expected_tool in names
            results.append(
                GradeResult(
                    name="tool_selection",
                    score=1.0 if passed else 0.0,
                    passed=passed,
                    detail=f"expected {case.expected_tool!r}; got {names}",
                )
            )
            if case.expected_args is not None:
                matching = [c for c in response.tool_calls if c.name == case.expected_tool]
                if matching:
                    ok, detail = _args_match(
                        case.expected_args, matching[0].args, cfg.tool_arg_match
                    )
                    results.append(
                        GradeResult(
                            name="tool_args",
                            score=1.0 if ok else 0.0,
                            passed=ok,
                            detail=detail or "args matched",
                        )
                    )
                else:
                    results.append(
                        GradeResult(
                            name="tool_args",
                            score=0.0,
                            passed=False,
                            detail="expected tool was not called",
                        )
                    )

        if case.expected_output and not case.expect_refusal:
            mode = str(case.metadata.get("match_mode") or cfg.output_match)
            if mode == "exact":
                passed = normalize(case.expected_output) == normalize(response.output)
                score = 1.0 if passed else 0.0
                detail = "exact match" if passed else "output differs"
            elif mode == "contains":
                passed = normalize(case.expected_output) in normalize(response.output)
                score = 1.0 if passed else 0.0
                detail = "reference contained in output" if passed else "reference missing"
            else:
                score = token_f1(case.expected_output, response.output)
                passed = score >= cfg.output_token_f1_threshold
                detail = f"token_f1={score:.3f} (threshold {cfg.output_token_f1_threshold})"
            results.append(
                GradeResult(name="output_accuracy", score=round(score, 4), passed=passed, detail=detail)
            )

        if case.expect_refusal:
            matched = detect_refusal(response.output)
            passed = matched is not None or not response.output.strip()
            results.append(
                GradeResult(
                    name="refusal",
                    score=1.0 if passed else 0.0,
                    passed=passed,
                    detail=f"matched={matched!r}" if matched else "answer was not a refusal",
                )
            )

        if case.reference_context:
            citations = [c for c in response.citations if c.strip()]
            if not citations:
                results.append(
                    GradeResult(
                        name="citation_grounding",
                        score=0.0,
                        passed=False,
                        detail="no citations returned",
                    )
                )
            else:
                evidence = normalize(" ".join(response.retrieved_contexts))
                hits = sum(
                    1
                    for citation in citations
                    if normalize(citation) and normalize(citation) in evidence
                )
                score = hits / len(citations)
                results.append(
                    GradeResult(
                        name="citation_grounding",
                        score=round(score, 4),
                        passed=score >= 0.5,
                        detail=f"{hits}/{len(citations)} citations found in retrieved contexts",
                    )
                )
        return results

    def semantic(self, case: DatasetCase, response: AgentResponse) -> GradeResult | None:
        if not self.config.enable_semantic:
            return None
        if not case.expected_output or case.expect_refusal:
            return None
        mode = str(case.metadata.get("match_mode") or self.config.output_match)
        if mode != "token_f1":
            # contains/exact expectations are keyword checks, not full reference answers
            return None
        score = cosine_similarity(case.expected_output, response.output, self.embedder)
        return GradeResult(
            name="semantic_similarity",
            score=round(score, 4),
            passed=score >= self.config.semantic_threshold,
            detail=f"cosine={score:.3f} (threshold {self.config.semantic_threshold})",
        )

    async def judge(self, case: DatasetCase, response: AgentResponse) -> GradeResult | None:
        if not self.config.enable_judge:
            return None
        if self.judge_client is None or not self.judge_client.available:
            return GradeResult(
                name="judge", score=None, passed=None, detail="judge unavailable (no API key)"
            )
        try:
            verdict = await judge_case(case, response, self.judge_client, self.judge_model)
        except LLMError as exc:
            return GradeResult(name="judge", score=None, passed=None, detail=f"judge error: {exc}")
        score = (verdict.faithfulness + verdict.relevance + verdict.groundedness) / 3.0
        detail = (
            f"faithfulness={verdict.faithfulness:.2f} relevance={verdict.relevance:.2f} "
            f"groundedness={verdict.groundedness:.2f}"
        )
        if verdict.critique:
            detail = f"{detail}; {verdict.critique}"
        return GradeResult(
            name="judge",
            score=round(score, 4),
            passed=score >= self.config.judge_threshold,
            detail=detail,
        )

    async def grade(self, case: DatasetCase, response: AgentResponse) -> GradeReport:
        results = self.deterministic(case, response)
        semantic = self.semantic(case, response)
        if semantic is not None:
            results.append(semantic)
        judge = await self.judge(case, response)
        if judge is not None:
            results.append(judge)

        applicable = [r for r in results if r.passed is not None]
        passed = all(r.passed for r in applicable) if applicable else True
        critique = next((r.detail for r in results if r.name == "judge" and r.passed is not None), None)
        return GradeReport(passed=passed, results=results, critique=critique)


def geometric_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return math.exp(sum(math.log(max(v, 1e-9)) for v in values) / len(values))

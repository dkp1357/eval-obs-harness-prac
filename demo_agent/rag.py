"""Hybrid RAG for the demo agent: header chunking, domain filter, BM25 + dense RRF.

Pipeline (each stage emits a child span under the agent request trace):
``search_kb`` -> ``embed_query`` -> ``bm25_search`` -> ``rrf_merge`` -> ``rerank``.

Dense embeddings and the cross-encoder reranker use ``sentence-transformers``
when installed; otherwise a deterministic hashing embedder keeps the pipeline
functional with zero model downloads.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import zlib
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from eval_obs_harness.telemetry import Telemetry

LOG = logging.getLogger(__name__)

_HEADER_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$", re.MULTILINE)
_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_WORD_RE = re.compile(r"[a-z0-9_]+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "me", "my", "of", "on", "or", "our", "please", "should", "so",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your",
}

MAX_WORDS_PER_CHUNK = 350
OVERLAP_RATIO = 0.15
RRF_K = 60
RRF_BM25_WEIGHT = 1.0
RRF_DENSE_WEIGHT = 0.5
RERANK_CANDIDATES = 10


def tokenize(text: str) -> list[str]:
    return [tok for tok in _WORD_RE.findall((text or "").lower()) if tok not in STOPWORDS]


def query_coverage(query: str, text: str) -> float:
    """Fraction of distinct non-stopword query terms present in ``text``."""
    q = set(tokenize(query))
    if not q:
        return 0.0
    return len(q & set(tokenize(text))) / len(q)


class HashingEmbedder:
    """Deterministic feature-hashing embedder (stable across processes via crc32)."""

    name = "hashing-512"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        **_: Any,
    ) -> np.ndarray:
        matrix = np.zeros((len(sentences), self.dim), dtype=np.float32)
        for row, text in enumerate(sentences):
            tokens = _WORD_RE.findall((text or "").lower())
            grams = tokens + [f"{a}_{b}" for a, b in pairwise(tokens)]
            for gram in grams:
                matrix[row, zlib.crc32(gram.encode("utf-8")) % self.dim] += 1.0
            if normalize_embeddings:
                norm = float(np.linalg.norm(matrix[row]))
                if norm:
                    matrix[row] /= norm
        return matrix if convert_to_numpy else matrix.tolist()  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class Chunk:
    doc_id: str
    domain: str
    source: str
    title: str
    section: str
    text: str

    def public(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "domain": self.domain,
            "source": self.source,
            "section": self.section,
            "text": self.text,
        }


@dataclass(slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0

    def public(self) -> dict[str, Any]:
        payload = self.chunk.public()
        payload["score"] = round(self.score, 6)
        return payload


def _parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            meta: dict[str, str] = {}
            for raw in lines[1:idx]:
                if ":" not in raw:
                    continue
                key, _, value = raw.partition(":")
                value = value.strip()
                try:
                    parsed = json.loads(value)
                    meta[key.strip()] = parsed if isinstance(parsed, str) else value
                except json.JSONDecodeError:
                    meta[key.strip()] = value
            return meta, "\n".join(lines[idx + 1 :])
    return {}, text


def _window(words: list[str], max_words: int, overlap_ratio: float) -> list[list[str]]:
    if len(words) <= max_words:
        return [words]
    overlap = max(1, int(max_words * overlap_ratio))
    step = max_words - overlap
    windows: list[list[str]] = []
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        if not window:
            break
        windows.append(window)
        if start + max_words >= len(words):
            break
    return windows


def chunk_markdown(text: str, *, doc_id: str, domain: str, source: str) -> list[Chunk]:
    meta, body = _parse_front_matter(text)
    doc_id = meta.get("doc_id", doc_id)
    domain = meta.get("domain", domain)
    source = meta.get("source", source)
    title = meta.get("title", "")
    if not title:
        found = _TITLE_RE.search(body)
        title = found.group(1).strip() if found else doc_id
    body = _TITLE_RE.sub("", body, count=1).strip()

    matches = list(_HEADER_RE.finditer(body))
    sections: list[tuple[str, str]] = []
    if not matches:
        sections.append(("Body", body))
    else:
        if matches[0].start() > 0:
            intro = body[: matches[0].start()].strip()
            if intro:
                sections.append(("Intro", intro))
        current_h2 = ""
        for i, match in enumerate(matches):
            level, heading = match.group(1), match.group(2).strip()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            content = body[match.end() : end].strip()
            if level == "##":
                current_h2 = heading
                path = heading
            else:
                path = f"{current_h2} > {heading}" if current_h2 else heading
            sections.append((path, content))

    chunks: list[Chunk] = []
    previous_tail: list[str] = []
    for section, content in sections:
        words = content.split()
        if not words:
            continue
        overlap = max(1, int(MAX_WORDS_PER_CHUNK * OVERLAP_RATIO))
        words = previous_tail[-overlap:] + words
        for window in _window(words, MAX_WORDS_PER_CHUNK, OVERLAP_RATIO):
            chunk_text = f"{title} — {section}\n{' '.join(window)}"
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    domain=domain,
                    source=source,
                    title=title,
                    section=section,
                    text=chunk_text,
                )
            )
        previous_tail = words[-overlap:]
    return chunks


def load_kb(kb_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    if not kb_dir.exists():
        return chunks
    for path in sorted(kb_dir.rglob("*.md")):
        domain = path.parent.name
        text = path.read_text(encoding="utf-8")
        chunks.extend(
            chunk_markdown(text, doc_id=path.stem, domain=domain, source=f"kb/{domain}/{path.name}")
        )
    return chunks


@dataclass
class _DomainIndex:
    chunks: list[Chunk]
    bm25: BM25Okapi
    tokens: list[list[str]]
    dense: np.ndarray | None = None
    dense_attempted: bool = False


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        *,
        dense: bool = True,
        dense_model: str = "all-MiniLM-L6-v2",
        rerank: bool = False,
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        telemetry: Telemetry | None = None,
    ) -> None:
        self.chunks = chunks
        self.dense_enabled = dense
        self.dense_model = dense_model
        self.rerank_enabled = rerank
        self.rerank_model = rerank_model
        self.telemetry = telemetry
        self._encoder: Any = None
        self._reranker: Any = None
        self._init_lock = threading.Lock()
        self._indexes: dict[str, _DomainIndex] = {}
        by_domain: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            by_domain.setdefault(chunk.domain, []).append(chunk)
        for domain, domain_chunks in by_domain.items():
            tokenized = [tokenize(f"{c.section} {c.text}") or ["_"] for c in domain_chunks]
            self._indexes[domain] = _DomainIndex(
                chunks=domain_chunks, bm25=BM25Okapi(tokenized), tokens=tokenized
            )

    @property
    def domains(self) -> list[str]:
        return sorted(self._indexes)

    def chunks_for_doc(self, doc_id: str) -> list[Chunk]:
        return [chunk for chunk in self.chunks if chunk.doc_id == doc_id]

    def _span(self, name: str, attrs: dict[str, Any] | None = None) -> Any:
        if self.telemetry is not None:
            return self.telemetry.span(name, attrs or {})
        from contextlib import nullcontext

        return nullcontext()

    def _get_encoder(self) -> Any:
        if self._encoder is None:
            with self._init_lock:
                if self._encoder is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        self._encoder = SentenceTransformer(self.dense_model)
                    except Exception:
                        LOG.info("sentence-transformers unavailable; using hashing embedder")
                        self._encoder = HashingEmbedder()
        return self._encoder

    def _get_reranker(self) -> Any:
        if self._reranker is None and self.rerank_enabled:
            with self._init_lock:
                if self._reranker is None:
                    try:
                        from sentence_transformers import CrossEncoder

                        self._reranker = CrossEncoder(self.rerank_model)
                    except Exception:
                        LOG.info("cross-encoder unavailable; skipping rerank")
                        self._reranker = False
        return self._reranker or None

    def _dense_matrix(self, domain: str) -> np.ndarray | None:
        if not self.dense_enabled:
            return None
        index = self._indexes.get(domain)
        if index is None:
            return None
        if not index.dense_attempted:
            index.dense_attempted = True
            try:
                encoder = self._get_encoder()
                matrix = encoder.encode(
                    [c.text for c in index.chunks],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                )
                index.dense = np.asarray(matrix, dtype=np.float32)
            except Exception:
                LOG.warning("dense encoding failed; falling back to BM25-only", exc_info=True)
                index.dense = None
        return index.dense

    def search_sync(
        self, query: str, domain: str, top_k: int = 4, *, use_rerank: bool | None = None
    ) -> list[ScoredChunk]:
        index = self._indexes.get(domain)
        if index is None or not query.strip():
            return []
        n = len(index.chunks)

        with self._span("bm25_search", {"domain": domain, "corpus_chunks": n}):
            query_tokens = tokenize(query) or ["_"]
            bm25_scores = np.asarray(index.bm25.get_scores(query_tokens), dtype=np.float32)
            bm25_ranked = sorted(range(n), key=lambda i: (-bm25_scores[i], i))

        dense_scores: np.ndarray | None = None
        dense_ranked: list[int] = []
        matrix = self._dense_matrix(domain)
        if matrix is not None:
            with self._span("embed_query", {"domain": domain}):
                query_vec = np.asarray(
                    self._get_encoder().encode([query], normalize_embeddings=True),
                    dtype=np.float32,
                )[0]
            dense_scores = matrix @ query_vec
            dense_ranked = sorted(range(n), key=lambda i: (-dense_scores[i], i))

        with self._span("rrf_merge", {"domain": domain, "dense": bool(dense_ranked)}):
            chunk_fused: dict[int, float] = {}
            bm25_doc: dict[str, float] = {}
            for rank, idx in enumerate(bm25_ranked):
                contribution = RRF_BM25_WEIGHT / (RRF_K + rank + 1)
                chunk_fused[idx] = chunk_fused.get(idx, 0.0) + contribution
                doc_id = index.chunks[idx].doc_id
                bm25_doc[doc_id] = max(bm25_doc.get(doc_id, 0.0), contribution)
            dense_doc: dict[str, float] = {}
            for rank, idx in enumerate(dense_ranked):
                contribution = RRF_DENSE_WEIGHT / (RRF_K + rank + 1)
                chunk_fused[idx] = chunk_fused.get(idx, 0.0) + contribution
                doc_id = index.chunks[idx].doc_id
                dense_doc[doc_id] = max(dense_doc.get(doc_id, 0.0), contribution)

            # Rank documents by the best fused evidence from either retriever,
            # then place each document's best-matching chunks first. Overlapping
            # chunks of one long technote compete as a single document and the
            # winning document's answer-bearing chunk leads.
            doc_scores: dict[str, float] = {
                doc_id: max(bm25_doc.get(doc_id, 0.0), dense_doc.get(doc_id, 0.0))
                for doc_id in set(bm25_doc) | set(dense_doc)
            }
            doc_chunks: dict[str, list[int]] = {}
            for idx in chunk_fused:
                doc_chunks.setdefault(index.chunks[idx].doc_id, []).append(idx)
            ordered_docs = sorted(doc_scores, key=lambda d: (-doc_scores[d], d))
            order: list[int] = []
            for doc_id in ordered_docs:
                order.extend(
                    sorted(
                        doc_chunks[doc_id],
                        key=lambda i: (
                            -chunk_fused[i],
                            -float(bm25_scores[i]),
                            i,
                        ),
                    )
                )

        candidates = [
            ScoredChunk(
                chunk=index.chunks[i],
                score=chunk_fused[i],
                bm25_score=float(bm25_scores[i]),
                dense_score=float(dense_scores[i]) if dense_scores is not None else 0.0,
            )
            for i in order[: max(top_k, RERANK_CANDIDATES)]
        ]

        want_rerank = self.rerank_enabled if use_rerank is None else use_rerank
        if want_rerank and candidates:
            reranker = self._get_reranker()
            if reranker is not None:
                with self._span("rerank", {"domain": domain, "candidates": len(candidates)}):
                    pairs = [(query, c.chunk.text) for c in candidates]
                    scores = np.asarray(reranker.predict(pairs), dtype=np.float32)
                    for cand, score in zip(candidates, scores, strict=True):
                        cand.score = float(score)
                    candidates.sort(key=lambda c: -c.score)
        return candidates[:top_k]

    async def search(
        self, query: str, domain: str, top_k: int = 4, *, use_rerank: bool | None = None
    ) -> list[ScoredChunk]:
        return await asyncio.to_thread(
            self.search_sync, query, domain, top_k, use_rerank=use_rerank
        )

"""Hybrid retrieval over one meeting's transcript.

Pipeline: segments -> chunks (~30 s of speech, 1-segment overlap) ->
two retrievers -> reciprocal rank fusion (RRF).

* BM25 (keyword): exact names, numbers and jargon ("18%", "SKU", "James").
  Pure Python, no dependencies.
* Dense (embeddings): paraphrases ("who is doing the data pull?" finds
  "I'll have James pull that"). Uses fastembed: ONNX-quantised
  bge-small-en-v1.5 on CPU, no torch. Optional: without it the system runs
  keyword-only and says so in /api/info.

RRF needs no score calibration between the two retrievers, which is why it
is the usual default for hybrid search.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Protocol

from asrserve.meetings.models import Meeting, Segment, format_clock

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9%$]+(?:[.'][a-z0-9]+)*")
_STOP = {"a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for", "from", "has", "have", "i", "if", "in", "is", "it", "its", "of", "on", "or", "so", "that", "the", "this", "to", "was", "we", "were", "what", "when", "where", "which", "who", "will", "with", "you", "your", "our", "us", "they", "them", "he", "she"}
RRF_K = 60


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOP:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if len(tok) > len(suffix) + 2 and tok.endswith(suffix):
                tok = tok[: -len(suffix)]
                break
        out.append(tok)
    return out


@dataclass
class Chunk:
    id: int
    start: float
    end: float
    segment_ids: list[int]
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float
    matched_by: list[str] = field(default_factory=list)


def chunk_segments(segments: list[Segment], *, max_words: int = 80, overlap: int = 1) -> list[Chunk]:
    """Group consecutive segments into chunks of up to ``max_words``, overlapping by ``overlap`` segments."""
    chunks: list[Chunk] = []
    i = 0
    while i < len(segments):
        group = [segments[i]]
        words = len(segments[i].text.split())
        j = i + 1
        while j < len(segments) and words + len(segments[j].text.split()) <= max_words:
            group.append(segments[j])
            words += len(segments[j].text.split())
            j += 1
        chunks.append(
            Chunk(
                id=len(chunks),
                start=group[0].start,
                end=group[-1].end,
                segment_ids=[s.id for s in group],
                text="\n".join(s.label for s in group),
            )
        )
        if j >= len(segments):
            break
        i = max(j - overlap, i + 1)
    return chunks


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, doc in zip(self.tf, self.docs, strict=True):
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl))
            out.append(s)
        return out


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


@lru_cache
def get_embedder() -> Embedder | None:
    from asrserve.config import get_settings

    settings = get_settings()
    if not settings.use_embeddings:
        return None
    try:
        return FastEmbedder(settings.embedding_model)
    except Exception as exc:  # noqa: BLE001 -- not installed, or model download failed
        log.warning("Dense retrieval disabled (%s). Falling back to BM25 only.", exc)
        return None


def warm_embedder_in_background() -> None:
    """Load the embedding model at startup without blocking the server (first run downloads ~130 MB)."""
    import threading

    threading.Thread(target=get_embedder, name="warm-embedder", daemon=True).start()


def embedder_status() -> tuple[str, str | None]:
    """('ready', model) | ('off', None) | ('loading', None). Never blocks."""
    if get_embedder.cache_info().currsize == 0:
        return "loading", None
    emb = get_embedder()
    return ("ready", emb.name) if emb else ("off", None)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _ranks(scores: list[float], *, min_score: float) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [i for i in order if scores[i] > min_score]


def _fuse(rankings: dict[str, list[int]], k: int) -> list[tuple[int, float, list[str]]]:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (RRF_K + rank)."""
    fused: dict[int, tuple[float, list[str]]] = {}
    for name, ranked in rankings.items():
        for rank, idx in enumerate(ranked):
            score, names = fused.get(idx, (0.0, []))
            fused[idx] = (score + 1.0 / (RRF_K + rank + 1), [*names, name])
    best = sorted(fused.items(), key=lambda kv: kv[1][0], reverse=True)[:k]
    return [(idx, score, names) for idx, (score, names) in best]


def _rankings(query: str, bm25: BM25, vectors: list[list[float]] | None, embedder: Embedder | None) -> dict[str, list[int]]:
    rankings = {"keyword": _ranks(bm25.scores(query), min_score=0.0)}
    if vectors is not None and embedder is not None:
        qv = embedder.embed_query(query)
        rankings["semantic"] = _ranks([_cosine(qv, v) for v in vectors], min_score=-1.0)
    return rankings


class MeetingIndex:
    """Hybrid index over one meeting."""

    def __init__(self, meeting: Meeting, embedder: Embedder | None = None):
        self.meeting = meeting
        self.chunks = chunk_segments(meeting.segments)
        self.bm25 = BM25([c.text for c in self.chunks])
        self.embedder = embedder
        self.vectors = embedder.embed_passages([c.text for c in self.chunks]) if embedder and self.chunks else None

    @property
    def mode(self) -> str:
        return "hybrid" if self.vectors is not None else "keyword"

    def search(self, query: str, k: int = 4) -> list[Hit]:
        """Top-k chunks, returned in time order so the model reads them chronologically."""
        return sorted(self.ranked(query, k), key=lambda h: h.chunk.start)

    def ranked(self, query: str, k: int = 4) -> list[Hit]:
        """Top-k chunks by fused score (best first). Used by the retrieval eval."""
        if not self.chunks:
            return []
        fused = _fuse(_rankings(query, self.bm25, self.vectors, self.embedder), k)
        return [Hit(chunk=self.chunks[i], score=score, matched_by=names) for i, score, names in fused]


@dataclass
class CorpusHit:
    meeting: Meeting
    chunk: Chunk
    score: float
    matched_by: list[str]


class CorpusIndex:
    """Hybrid index over several meetings, for "what did we say last time?" questions.

    One BM25 over all chunks (so scores are comparable across meetings) and the
    per-meeting embeddings reused from each MeetingIndex, so nothing is embedded twice.
    """

    def __init__(self, meetings: list[Meeting]):
        self.items: list[tuple[Meeting, Chunk]] = []
        vectors: list[list[float]] = []
        has_vectors = True
        self.embedder: Embedder | None = None
        for m in meetings:
            idx = get_index(m)
            self.embedder = self.embedder or idx.embedder
            has_vectors = has_vectors and idx.vectors is not None
            for i, chunk in enumerate(idx.chunks):
                self.items.append((m, chunk))
                if idx.vectors is not None:
                    vectors.append(idx.vectors[i])
        self.bm25 = BM25([c.text for _, c in self.items])
        self.vectors = vectors if has_vectors and self.items else None

    @property
    def mode(self) -> str:
        return "hybrid" if self.vectors is not None else "keyword"

    def ranked(self, query: str, k: int = 6) -> list[CorpusHit]:
        if not self.items:
            return []
        fused = _fuse(_rankings(query, self.bm25, self.vectors, self.embedder), k)
        return [CorpusHit(*self.items[i], score=score, matched_by=names) for i, score, names in fused]


_INDEX_CACHE: dict[tuple[str, int], MeetingIndex] = {}
_CORPUS_CACHE: dict[tuple, CorpusIndex] = {}


def get_index(meeting: Meeting) -> MeetingIndex:
    """Build (or reuse) the index for a meeting. Keyed by id + segment count."""
    key = (meeting.id, len(meeting.segments))
    if key not in _INDEX_CACHE:
        if len(_INDEX_CACHE) > 64:
            _INDEX_CACHE.clear()
        _INDEX_CACHE[key] = MeetingIndex(meeting, get_embedder())
    return _INDEX_CACHE[key]


def get_corpus_index(meetings: list[Meeting]) -> CorpusIndex:
    key = tuple((m.id, len(m.segments)) for m in meetings)
    if key not in _CORPUS_CACHE:
        if len(_CORPUS_CACHE) > 8:
            _CORPUS_CACHE.clear()
        _CORPUS_CACHE[key] = CorpusIndex(meetings)
    return _CORPUS_CACHE[key]


def chunk_lines(chunk: Chunk, meeting: Meeting, prefix: str = "") -> list[str]:
    """Transcript lines of a chunk, labelled '[M1 01:22] Speaker: text' (prefix '' for the current meeting)."""
    ids = set(chunk.segment_ids)
    return [_label(s, prefix) for s in meeting.segments if s.id in ids]


def _label(s: Segment, prefix: str = "") -> str:
    who = f"{s.speaker}: " if s.speaker else ""
    return f"[{prefix}{format_clock(s.start)}] {who}{s.text}"


def hit_to_dict(hit: Hit, meeting: Meeting, prefix: str = "") -> dict:
    return {
        "time": f"{format_clock(hit.chunk.start)}-{format_clock(hit.chunk.end)}",
        "matched_by": hit.matched_by,
        "lines": chunk_lines(hit.chunk, meeting, prefix),
    }

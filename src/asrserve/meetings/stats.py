"""Usage accounting: what each question cost, and what the shortcuts saved.

Stored at ``<workspace>/meta/stats.json``.

Two sinks:
* a small JSON file per workspace (``<workspace>/stats.json``), shown in the web app
  and returned by ``GET /api/stats``;
* Prometheus counters on ``/metrics`` for the whole server (for Grafana / Cloud Monitoring).

"Saved" numbers are measured, not guessed: a cache hit saves exactly the tokens,
model calls and time the original answer took. Small talk saves at least one model
call; its token saving is estimated from the average cost of one model call.
"""

from __future__ import annotations

import json
import statistics
import threading
from pathlib import Path
from typing import Any

from prometheus_client import Counter, Histogram

ROUTES = ("agent", "cache", "small_talk")

QUESTIONS = Counter("asrserve_questions_total", "Questions answered, by route", ["route"])
TOKENS_USED = Counter("asrserve_llm_tokens_used_total", "LLM tokens spent by the agent")
TOKENS_SAVED = Counter("asrserve_llm_tokens_saved_total", "LLM tokens avoided by the answer cache")
LLM_CALLS = Counter("asrserve_llm_calls_total", "LLM calls made by the agent")
ANSWER_SECONDS = Histogram(
    "asrserve_answer_seconds", "Time to answer, by route", ["route"],
    buckets=(0.01, 0.05, 0.1, 0.5, 1, 2, 3, 5, 8, 13, 20, 30),
)
ASR_SECONDS = Histogram("asrserve_transcription_seconds", "Whisper processing time per upload",
                        buckets=(1, 2, 5, 10, 20, 40, 60, 120, 300, 600))

_lock = threading.Lock()


def _empty() -> dict[str, Any]:
    return {
        "questions": dict.fromkeys(ROUTES, 0),
        "tokens_used": 0,
        "tokens_saved_cache": 0,
        "llm_calls": 0,
        "llm_calls_saved": 0,
        "time_saved_ms": 0,
        "agent_latency_ms": [],  # last 500 agent answers
        "rate_limit_waits": 0,
        "tool_call_retries": 0,
        "errors": 0,
        "transcriptions": 0,
        "audio_seconds": 0.0,
        "asr_seconds": 0.0,
        "silence_removed_seconds": 0.0,
    }


def _path(root: Path) -> Path:
    return Path(root) / "meta" / "stats.json"  # a subfolder, so it never looks like a meeting file


def load(root: Path) -> dict[str, Any]:
    try:
        data = json.loads(_path(root).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return _empty()
    base = _empty()
    base.update(data)
    base["questions"] = {**dict.fromkeys(ROUTES, 0), **data.get("questions", {})}
    return base


def _save(root: Path, data: dict[str, Any]) -> None:
    path = _path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


def record_answer(root: Path, answer: dict[str, Any], cached_from: dict[str, Any] | None = None) -> None:
    route = answer.get("route", "agent")
    QUESTIONS.labels(route).inc()
    ANSWER_SECONDS.labels(route).observe((answer.get("latency_ms") or 0) / 1000)
    with _lock:
        data = load(root)
        data["questions"][route] = data["questions"].get(route, 0) + 1
        if route == "agent":
            tokens = (answer.get("input_tokens") or 0) + (answer.get("output_tokens") or 0)
            data["tokens_used"] += tokens
            data["llm_calls"] += answer.get("llm_calls") or 0
            data["rate_limit_waits"] += answer.get("rate_limit_waits") or 0
            data["tool_call_retries"] += answer.get("retries") or 0
            data["agent_latency_ms"] = [*data["agent_latency_ms"], answer.get("latency_ms") or 0][-500:]
            TOKENS_USED.inc(tokens)
            LLM_CALLS.inc(answer.get("llm_calls") or 0)
        elif route == "cache" and cached_from:
            saved = (cached_from.get("input_tokens") or 0) + (cached_from.get("output_tokens") or 0)
            data["tokens_saved_cache"] += saved
            data["llm_calls_saved"] += cached_from.get("llm_calls") or 0
            data["time_saved_ms"] += cached_from.get("latency_ms") or 0
            TOKENS_SAVED.inc(saved)
        elif route == "small_talk":
            data["llm_calls_saved"] += 1
        _save(root, data)


def record_error(root: Path) -> None:
    with _lock:
        data = load(root)
        data["errors"] += 1
        _save(root, data)


def record_transcription(root: Path, performance: dict[str, Any]) -> None:
    ASR_SECONDS.observe(performance.get("asr_seconds") or 0)
    with _lock:
        data = load(root)
        data["transcriptions"] += 1
        data["audio_seconds"] += performance.get("duration") or 0
        data["asr_seconds"] += performance.get("asr_seconds") or 0
        data["silence_removed_seconds"] += performance.get("silence_removed") or 0
        _save(root, data)


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def summary(root: Path) -> dict[str, Any]:
    d = load(root)
    q = d["questions"]
    total = sum(q.values())
    per_call = d["tokens_used"] / d["llm_calls"] if d["llm_calls"] else None
    small_talk_est = round(q.get("small_talk", 0) * per_call) if per_call else 0
    lat = d["agent_latency_ms"]
    return {
        "questions": {**q, "total": total},
        "served_without_llm": (q.get("cache", 0) + q.get("small_talk", 0)) / total if total else None,
        "cache_hit_rate": q.get("cache", 0) / (q.get("cache", 0) + q.get("agent", 0)) if q.get("cache", 0) + q.get("agent", 0) else None,
        "tokens": {
            "used": d["tokens_used"],
            "saved_by_cache": d["tokens_saved_cache"],
            "saved_by_small_talk_estimated": small_talk_est,
            "per_agent_answer": round(d["tokens_used"] / q["agent"]) if q.get("agent") else None,
            "per_llm_call": round(per_call) if per_call else None,
        },
        "llm_calls": {"made": d["llm_calls"], "saved": d["llm_calls_saved"]},
        "latency_ms": {
            "agent_p50": _pct(lat, 50),
            "agent_p95": _pct(lat, 95),
            "time_saved_by_cache": d["time_saved_ms"],
        },
        "reliability": {
            "rate_limit_waits": d["rate_limit_waits"],
            "tool_call_retries": d["tool_call_retries"],
            "errors": d["errors"],
        },
        "transcription": {
            "uploads": d["transcriptions"],
            "audio_minutes": round(d["audio_seconds"] / 60, 1),
            "processing_minutes": round(d["asr_seconds"] / 60, 1),
            "silence_removed_minutes": round(d["silence_removed_seconds"] / 60, 1),
            "avg_rtf": round(d["asr_seconds"] / d["audio_seconds"], 3) if d["audio_seconds"] else None,
        },
    }

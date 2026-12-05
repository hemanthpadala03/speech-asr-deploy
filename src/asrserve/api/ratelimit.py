"""Tiny in-memory rate limiter for a public demo.

Rolling one-hour window per client IP. In-memory means per instance: good
enough to stop one visitor from burning the free LLM quota; a multi-instance
deployment would move this to Redis or the API gateway.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

WINDOW_SECONDS = 3600


class RateLimiter:
    def __init__(self, name: str):
        self.name = name
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, *, now: float | None = None) -> None:
        if limit <= 0:
            return
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= limit:
                retry = int(WINDOW_SECONDS - (now - hits[0])) + 1
                raise HTTPException(
                    status_code=429,
                    detail=f"This demo allows {limit} {self.name} per hour. Try again in {retry // 60 + 1} min.",
                    headers={"Retry-After": str(retry)},
                )
            hits.append(now)
            if len(self._hits) > 10_000:  # forget idle clients
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


uploads = RateLimiter("uploads")
questions = RateLimiter("questions")
mcp_calls = RateLimiter("MCP tool calls")

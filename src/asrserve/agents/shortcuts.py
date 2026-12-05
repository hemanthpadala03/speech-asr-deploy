"""Cheap paths in front of the agent, so not every message costs LLM calls.

1. Small talk ("hi", "thanks", "ok") gets a fixed reply. No model call, no tools.
2. Answer cache: the same question about the same meeting, with the same set of
   meetings in the workspace, returns the stored answer in milliseconds. The
   cache lives in each meeting's Q&A log, so it survives restarts and is
   invalidated automatically when a meeting is added or removed.

Follow-ups such as "and what did he say about it?" depend on the chat so far, so
their cache key also includes the previous question: they're only reused after
that same earlier question.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from typing import Any

from asrserve.meetings.models import Meeting

_WORD = re.compile(r"[a-z0-9%]+")
_SMALL_TALK = {
    "greeting": {"hi", "hey", "hello", "hallo", "yo", "hiya", "good morning", "good afternoon", "good evening",
                 "hi there", "hello there", "hey there", "moin", "servus"},
    "thanks": {"thanks", "thank you", "thx", "ty", "danke", "thanks a lot", "thank you so much", "cheers", "great thanks",
               "perfect thanks", "ok thanks", "okay thanks"},
    "ack": {"ok", "okay", "k", "cool", "nice", "great", "got it", "alright", "perfect", "sure", "fine", "good"},
    "bye": {"bye", "goodbye", "see you", "cya", "tschuss", "ciao"},
}
_REPLIES = {
    "greeting": "Hi! Ask me anything about this meeting, or about earlier ones. For example: what was decided, "
                "who owns which action item, or whether last week's promises were kept.",
    "thanks": "You're welcome. Ask another question whenever you like.",
    "ack": "Okay. Ask me anything about this meeting when you're ready.",
    "bye": "Bye! Your meetings and answers stay saved here.",
}
# Words that point back into the conversation; questions with them aren't cached.
_FOLLOW_UP_WORDS = {"it", "that", "they", "them", "he", "she", "him", "her", "those", "these", "else", "more",
                    "also", "again", "same", "previous answer", "above", "his", "their", "its"}


def normalize(text: str) -> str:
    """'  Who owns the Cost data?? ' -> 'who owns the cost data'."""
    return " ".join(_WORD.findall(text.lower()))


def small_talk(question: str) -> str | None:
    norm = normalize(question).replace("tschüss", "tschuss")
    for kind, phrases in _SMALL_TALK.items():
        if norm in phrases:
            return _REPLIES[kind]
    return None


def is_standalone(question: str) -> bool:
    words = normalize(question).split()
    return len(words) >= 3 and not (set(words) & _FOLLOW_UP_WORDS)


def context_key(meetings: list[Meeting]) -> str:
    """Changes whenever a meeting is added, removed or re-transcribed."""
    sig = "|".join(sorted(f"{m.id}:{len(m.segments)}" for m in meetings))
    return hashlib.sha1(sig.encode()).hexdigest()[:12]


def cache_key(question: str, history: list[dict[str, str]] | None = None) -> str:
    """Standalone questions are keyed on themselves; follow-ups also on the previous question."""
    norm = normalize(question)
    if is_standalone(question):
        return norm
    # the question it follows up on: skip small talk and earlier repeats of this same question
    previous = next(
        (
            t.get("content", "")
            for t in reversed(history or [])
            if t.get("role") == "user" and not small_talk(t.get("content", "")) and normalize(t.get("content", "")) != norm
        ),
        "",
    )
    return f"{norm} || after: {normalize(previous)}"


def find_cached(meeting: Meeting, key: str, ctx_key: str) -> dict[str, Any] | None:
    for entry in reversed(meeting.qa):
        if entry.get("cacheable") and entry.get("norm") == key and entry.get("context") == ctx_key:
            return entry
    return None


def cacheable(answer: dict[str, Any]) -> bool:
    """Only cache clean, side-effect-free answers."""
    if "save_follow_up_draft" in (answer.get("tools_used") or []):
        return False  # repeating it should save another draft, not replay the old reply
    grounded = answer.get("grounded")
    return grounded is None or grounded >= 1.0


def instant_answer(text: str, route: str, *, model: str = "none", cached: dict[str, Any] | None = None) -> dict[str, Any]:
    event: dict[str, Any] = {
        "type": "answer",
        "text": text,
        "citations": (cached or {}).get("citations") or [],
        "grounded": (cached or {}).get("grounded"),
        "steps": 0,
        "latency_ms": 0,
        "llm_calls": 0,
        "tool_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "retries": 0,
        "model": model,
        "route": route,
    }
    if cached:
        event["cached_at"] = cached.get("asked_at")
        event["saved_tokens"] = (cached.get("input_tokens") or 0) + (cached.get("output_tokens") or 0)
    return event


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")

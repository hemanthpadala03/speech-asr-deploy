"""Shared operations on a meeting, used by both the REST API and the agent tools."""

from __future__ import annotations

from typing import Any

from asrserve.agents.assistant import Assistant
from asrserve.inference.model import TranscriptionResult
from asrserve.meetings.models import Meeting, Segment
from asrserve.meetings.store import MeetingStore


def meeting_from_transcription(result: TranscriptionResult, *, title: str, source: str) -> Meeting:
    segments = [
        Segment(
            id=i,
            start=s.start,
            end=s.end,
            text=s.text,
            avg_logprob=s.avg_logprob,
            no_speech_prob=s.no_speech_prob,
        )
        for i, s in enumerate(result.segments)
    ]
    return Meeting(
        id=Meeting.new_id(),
        title=title,
        source=source,
        segments=segments,
        duration=result.duration,
        language=result.language,
        performance={
            **result.options,
            "language_probability": result.language_probability,
            "duration": result.duration,
            "duration_after_vad": result.duration_after_vad,
            "silence_removed": result.silence_removed,
            "asr_seconds": result.asr_seconds,
            "rtf": result.rtf,
        },
    )


def ensure_summary(meeting: Meeting, copilot: Assistant, store: MeetingStore) -> tuple[str, dict[str, Any]]:
    """Return the cached summary, generating it on first use."""
    if meeting.summary is not None:
        return meeting.summary, {"cached": True}
    resp = copilot.run_task("summarize", transcript=meeting.transcript_text())
    meeting.summary = resp.text.strip()
    meeting.performance["summary_llm"] = {
        "model": f"{resp.provider}/{resp.model}",
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
    }
    store.save(meeting)
    return meeting.summary, {"cached": False, **meeting.performance["summary_llm"]}


def ensure_action_items(
    meeting: Meeting, copilot: Assistant, store: MeetingStore
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if meeting.action_items is not None:
        return meeting.action_items, {"cached": True}
    resp = copilot.run_task("extract_action_items", transcript=meeting.transcript_text())
    meeting.action_items = list((resp.structured or {}).get("action_items", []))
    store.save(meeting)
    return meeting.action_items, {"cached": False, "model": f"{resp.provider}/{resp.model}"}

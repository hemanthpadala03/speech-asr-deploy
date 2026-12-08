"""Data model for a stored meeting.

A meeting is a transcript (time-aligned segments) plus everything derived
from it: performance numbers from the ASR run, the cached summary and
action items, and follow-up drafts the agent saved. Everything is plain
JSON so it can live on disk today and in Postgres/Firestore tomorrow.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

_CLOCK = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{2})(?:\.(\d+))?$")


def format_clock(seconds: float) -> str:
    """12.3 -> '00:12', 3725 -> '1:02:05'."""
    total = int(seconds)
    hh, rem = divmod(total, 3600)
    mm, ss = divmod(rem, 60)
    return f"{hh}:{mm:02d}:{ss:02d}" if hh else f"{mm:02d}:{ss:02d}"


def parse_clock(value: str | float) -> float:
    """'01:12' -> 72.0, '1:02:05' -> 3725.0, 72 -> 72.0. Raises ValueError on junk."""
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip().strip("[]")
    try:
        return float(text)
    except ValueError:
        pass
    m = _CLOCK.match(text)
    if not m:
        raise ValueError(f"not a timestamp: {value!r}")
    hh, mm, ss, frac = m.groups()
    seconds = int(hh or 0) * 3600 + int(mm) * 60 + int(ss)
    return seconds + (float(f"0.{frac}") if frac else 0.0)


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    speaker: str | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None

    @property
    def label(self) -> str:
        who = f"{self.speaker}: " if self.speaker else ""
        return f"[{format_clock(self.start)}] {who}{self.text}"


@dataclass
class Meeting:
    id: str
    title: str
    source: str  # "upload", "recording" or "sample"
    segments: list[Segment]
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    duration: float | None = None
    language: str | None = None
    performance: dict[str, Any] = field(default_factory=dict)
    summary: str | None = None
    action_items: list[dict[str, Any]] | None = None
    drafts: list[dict[str, Any]] = field(default_factory=list)
    qa: list[dict[str, Any]] = field(default_factory=list)  # questions asked about this meeting, with answers
    audio: str | None = None  # file name of the stored recording, if kept

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:12]

    @property
    def speakers(self) -> list[str]:
        seen: dict[str, None] = {}
        for s in self.segments:
            if s.speaker:
                seen.setdefault(s.speaker, None)
        return list(seen)

    def speaker_stats(self) -> list[dict[str, Any]]:
        """Talk time, turns and words per labelled speaker, most talkative first."""
        stats: dict[str, dict[str, Any]] = {}
        prev = None
        for s in self.segments:
            if not s.speaker:
                prev = None
                continue
            st = stats.setdefault(s.speaker, {"speaker": s.speaker, "seconds": 0.0, "turns": 0, "words": 0,
                                              "first": s.start, "last": s.end})
            st["seconds"] += max(s.end - s.start, 0.0)
            st["words"] += len(s.text.split())
            st["turns"] += s.speaker != prev
            st["last"] = s.end
            prev = s.speaker
        total = sum(v["seconds"] for v in stats.values()) or 1.0
        out = sorted(stats.values(), key=lambda v: -v["seconds"])
        for v in out:
            v["share"] = round(v["seconds"] / total, 3)
            v["seconds"] = round(v["seconds"], 1)
        return out

    @property
    def end_time(self) -> float:
        if self.duration:
            return self.duration
        return self.segments[-1].end if self.segments else 0.0

    def transcript_text(self) -> str:
        return "\n".join(s.label for s in self.segments)

    def segments_between(self, start: float, end: float) -> list[Segment]:
        return [s for s in self.segments if s.end > start and s.start < end]

    def segment_at(self, t: float, tolerance: float = 2.0) -> Segment | None:
        """The segment containing t; else the closest one within ``tolerance`` seconds."""
        for s in self.segments:
            if s.start <= t < s.end:
                return s
        near = [s for s in self.segments if s.start - tolerance <= t <= s.end + tolerance]
        return min(near, key=lambda s: min(abs(s.start - t), abs(s.end - t)), default=None)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["speakers"] = self.speakers
        d["speaker_stats"] = self.speaker_stats()
        return d

    def summary_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "source": self.source,
            "created_at": self.created_at,
            "duration": self.end_time,
            "segments": len(self.segments),
            "speakers": self.speakers,
            "questions": len(self.qa),
            "action_items": None if self.action_items is None else len(self.action_items),
            "model": self.performance.get("model"),
            "has_audio": bool(self.audio),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Meeting:
        d = dict(d)
        d.pop("speakers", None)
        d.pop("speaker_stats", None)
        d["segments"] = [Segment(**s) for s in d.get("segments", [])]
        return cls(**d)

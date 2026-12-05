"""File-backed meeting store.

One JSON file per meeting under ``MEETINGS_DIR``. Small and dependency-free;
the interface (save / get / list) is what a Postgres or Firestore version
would implement too.
"""

from __future__ import annotations

import json
import re
import threading
from functools import lru_cache
from pathlib import Path

from asrserve.config import get_settings
from asrserve.meetings.models import Meeting, Segment

_HERE = Path(__file__).parent
_LINE = re.compile(r"^\[(?P<clock>[\d:]+)\]\s*(?P<speaker>[^:]+?):\s*(?P<text>.+)$")
_ID = re.compile(r"^[a-z0-9_-]{1,40}$")
SAMPLE_ID = "sample-kickoff"
# A two-meeting series so cross-meeting questions ("did James deliver?") can be demoed
SAMPLES: dict[str, dict] = {
    "sample-kickoff": {
        "file": "sample_meeting.txt",
        "title": "Client kickoff: fulfillment costs (sample, week 1)",
        "created_at": "2026-11-24T10:00:00+00:00",
    },
    "sample-checkin": {
        "file": "sample_checkin.txt",
        "title": "Check-in before the steering committee (sample, week 2)",
        "created_at": "2026-12-01T10:00:00+00:00",
    },
}


_WORKSPACE = re.compile(r"^[a-z0-9][a-z0-9-]{7,63}$")
DEFAULT_WORKSPACE = "default"


class MeetingStore:
    """Meetings of one workspace: ``<root>/<id>.json`` plus recordings in ``<root>/audio/``."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.audio_dir = self.root / "audio"
        self._cache: dict[str, Meeting] = {}
        self._lock = threading.Lock()

    def _path(self, meeting_id: str) -> Path:
        if not _ID.match(meeting_id):
            raise KeyError(meeting_id)
        return self.root / f"{meeting_id}.json"

    def save(self, meeting: Meeting) -> Meeting:
        path = self._path(meeting.id)
        tmp = path.with_suffix(".tmp")
        with self._lock:
            tmp.write_text(json.dumps(meeting.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(path)
            self._cache[meeting.id] = meeting
        return meeting

    def get(self, meeting_id: str) -> Meeting:
        if meeting_id in self._cache:
            return self._cache[meeting_id]
        path = self._path(meeting_id)
        if not path.exists():
            if meeting_id in SAMPLES:
                return self.save(load_sample_meeting(meeting_id))
            raise KeyError(meeting_id)
        meeting = Meeting.from_dict(json.loads(path.read_text(encoding="utf-8")))
        self._cache[meeting_id] = meeting
        return meeting

    def delete(self, meeting_id: str) -> None:
        path = self._path(meeting_id)
        with self._lock:
            self._cache.pop(meeting_id, None)
            path.unlink(missing_ok=True)
            for audio in self.audio_dir.glob(f"{meeting_id}.*"):
                audio.unlink(missing_ok=True)

    def save_audio(self, meeting_id: str, data: bytes, suffix: str) -> str:
        self._path(meeting_id)  # validates the id
        self.audio_dir.mkdir(exist_ok=True)
        name = f"{meeting_id}{suffix}"
        (self.audio_dir / name).write_bytes(data)
        return name

    def audio_path(self, meeting: Meeting) -> Path | None:
        if not meeting.audio:
            return None
        path = self.audio_dir / Path(meeting.audio).name
        return path if path.exists() else None

    def list(self) -> list[Meeting]:
        meetings = []
        for path in self.root.glob("*.json"):
            try:
                meetings.append(self.get(path.stem))
            except (KeyError, ValueError, TypeError):
                continue
        return sorted(meetings, key=lambda m: m.created_at, reverse=True)


def meeting_refs(meetings: list[Meeting]) -> dict[str, Meeting]:
    """Short, stable-in-a-session names for meetings: M1 = oldest. Used in prompts and citations."""
    ordered = sorted(meetings, key=lambda m: (m.created_at, m.id))
    return {f"M{i}": m for i, m in enumerate(ordered, start=1)}


def parse_timestamped_transcript(text: str, *, total_seconds: float | None = None) -> list[Segment]:
    """Parse '[mm:ss] Speaker: text' lines into segments. Each segment ends where the next starts."""
    from asrserve.meetings.models import parse_clock

    rows = []
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if m:
            speaker = m["speaker"].split("(")[0].strip()
            rows.append((parse_clock(m["clock"]), speaker, m["text"].strip()))
    segments = []
    for i, (start, speaker, body) in enumerate(rows):
        if i + 1 < len(rows):
            end = rows[i + 1][0]
        else:
            end = total_seconds or start + max(4.0, len(body.split()) / 2.5)
        segments.append(Segment(id=i, start=start, end=round(end, 2), text=body, speaker=speaker))
    return segments


def load_sample_meeting(meeting_id: str = SAMPLE_ID) -> Meeting:
    spec = SAMPLES[meeting_id]
    segments = parse_timestamped_transcript((_HERE / spec["file"]).read_text(encoding="utf-8"))
    return Meeting(
        id=meeting_id,
        title=spec["title"],
        source="sample",
        segments=segments,
        created_at=spec["created_at"],
        duration=segments[-1].end if segments else 0.0,
        language="en",
        performance={"note": "Typed sample transcript with speaker names. No audio, so no ASR timings."},
    )


def normalize_workspace(value: str | None) -> str:
    """Browser-generated workspace ids keep public visitors' meetings apart. Anything odd -> default."""
    value = (value or "").strip().lower()
    return value if _WORKSPACE.match(value) else DEFAULT_WORKSPACE


@lru_cache(maxsize=512)
def get_store(workspace: str = DEFAULT_WORKSPACE) -> MeetingStore:
    """The default workspace lives directly in MEETINGS_DIR (local use); others under MEETINGS_DIR/ws/<id>."""
    root = Path(get_settings().meetings_dir)
    workspace = normalize_workspace(workspace)
    return MeetingStore(root if workspace == DEFAULT_WORKSPACE else root / "ws" / workspace)

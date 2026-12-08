from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Turn:
    """One stretch of speech by one speaker (seconds)."""

    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.0)


def read_rttm(path: str | Path, file_id: str | None = None) -> list[Turn]:
    """Reads ``SPEAKER <file> 1 <start> <dur> <NA> <NA> <speaker> ...`` lines."""
    turns = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 8 or parts[0] != "SPEAKER":
            continue
        if file_id and parts[1] != file_id:
            continue
        start, dur = float(parts[3]), float(parts[4])
        turns.append(Turn(start, start + dur, parts[7]))
    return sorted(turns, key=lambda t: t.start)


def write_rttm(turns: list[Turn], file_id: str) -> str:
    return "".join(
        f"SPEAKER {file_id} 1 {t.start:.3f} {t.duration:.3f} <NA> <NA> {t.speaker} <NA> <NA>\n" for t in turns
    )

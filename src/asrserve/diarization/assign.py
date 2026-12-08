"""Label transcript segments with the speaker who talks most during each one."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from asrserve.diarization.turns import Turn


def assign_speakers(segments: Sequence[Any], turns: Sequence[Turn], *, prefix: str = "Speaker") -> list[str | None]:
    """Return one label per segment (objects with ``start``/``end``), or None where nobody overlaps.

    Speakers are renamed "Speaker 1", "Speaker 2", ... in order of first appearance,
    so labels are stable and readable whatever ids the diarizer produced.
    """
    order: dict[str, str] = {}
    for t in sorted(turns, key=lambda t: t.start):
        order.setdefault(t.speaker, f"{prefix} {len(order) + 1}")
    labels: list[str | None] = []
    for seg in segments:
        best, best_overlap = None, 0.0
        totals: dict[str, float] = {}
        for t in turns:
            ov = min(seg.end, t.end) - max(seg.start, t.start)
            if ov > 0:
                totals[t.speaker] = totals.get(t.speaker, 0.0) + ov
        for spk, ov in totals.items():
            if ov > best_overlap:
                best, best_overlap = spk, ov
        if best is None and turns:  # no overlap (e.g. VAD trimmed it): take the nearest turn
            mid = (seg.start + seg.end) / 2
            nearest = min(turns, key=lambda t: min(abs(mid - t.start), abs(mid - t.end)))
            if min(abs(mid - nearest.start), abs(mid - nearest.end)) < 1.0:
                best = nearest.speaker
        labels.append(order[best] if best is not None else None)
    return labels


def speaker_of(start: float, end: float, turns: Sequence[Turn]) -> str | None:
    best, best_ov = None, 0.0
    for t in turns:
        ov = min(end, t.end) - max(start, t.start)
        if ov > best_ov:
            best, best_ov = t.speaker, ov
    if best is None and turns:
        mid = (start + end) / 2
        nearest = min(turns, key=lambda t: 0.0 if t.start <= mid <= t.end else min(abs(mid - t.start), abs(mid - t.end)))
        best = nearest.speaker
    return best


def split_by_speaker(words: Sequence[tuple[float, float, str]], turns: Sequence[Turn]) -> list[tuple[str | None, float, float, str]]:
    """Word-level attribution: give each word its own speaker and cut a new segment at every change.

    Whisper segments often run across a speaker change (it segments by acoustics and
    punctuation, not by voice), so segment-level labelling puts the second speaker's first
    words in the first speaker's mouth. Word timestamps avoid that.
    Returns [(speaker, start, end, text)].
    """
    out: list[list] = []
    for ws, we, text in words:
        spk = speaker_of(ws, we, turns)
        if out and out[-1][0] == spk:
            out[-1][2] = we
            out[-1][3] += text if text.startswith(" ") else " " + text
        else:
            out.append([spk, ws, we, text.strip()])
    return [(s, a, b, t.strip()) for s, a, b, t in out]

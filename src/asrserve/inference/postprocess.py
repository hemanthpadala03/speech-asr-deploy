from __future__ import annotations

from asrserve.inference.model import TranscriptionResult


def _format_timestamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    hh, ms = divmod(ms, 3_600_000)
    mm, ms = divmod(ms, 60_000)
    ss, ms = divmod(ms, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def to_srt(result: TranscriptionResult) -> str:
    lines = []
    for i, seg in enumerate(result.segments, start=1):
        lines.append(str(i))
        lines.append(f"{_format_timestamp(seg.start)} --> {_format_timestamp(seg.end)}")
        lines.append(seg.text)
        lines.append("")
    return "\n".join(lines)


def format_clock(seconds: float) -> str:
    """12.3 -> '00:12', 3725 -> '1:02:05'."""
    total = int(seconds)
    hh, rem = divmod(total, 3600)
    mm, ss = divmod(rem, 60)
    return f"{hh}:{mm:02d}:{ss:02d}" if hh else f"{mm:02d}:{ss:02d}"


def to_timestamped_text(result: TranscriptionResult) -> str:
    """One line per segment: '[00:12 - 00:19] text'."""
    return "\n".join(
        f"[{format_clock(s.start)} - {format_clock(s.end)}] {s.text}" for s in result.segments
    )


def to_json(result: TranscriptionResult) -> str:
    import json

    return json.dumps(result.to_dict(), indent=2, ensure_ascii=False)

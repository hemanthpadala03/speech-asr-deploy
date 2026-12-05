"""Runs ONE Whisper configuration and prints a JSON result. Called in a fresh subprocess
per configuration by the benchmark suite, so memory numbers and caches don't leak
between configurations:

    echo '{"model": "base", "compute_type": "int8", "files": ["a.wav"]}' | python -m asrserve.bench.asr_worker
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from typing import Any

from asrserve.bench.metrics import PeakMemory, add_cuda_dll_dirs, edit_counts


class _FakeASR:
    """For tests (ASRSERVE_BENCH_FAKE=1): echoes the reference text, sleeps a little."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.speed = {"tiny": 0.002, "base": 0.004, "small": 0.01}.get(cfg["model"], 0.005)
        if cfg.get("compute_type") == "float32":
            self.speed *= 1.8

    def transcribe(self, path: str, **_: Any):
        from asrserve.inference.model import TranscriptionResult, TranscriptSegment

        refs = self.cfg.get("references") or []
        idx = self.cfg["files"].index(path)
        text = refs[idx] if idx < len(refs) else "hello world"
        if self.cfg["model"] == "tiny" and text:
            text = " ".join(text.split()[:-1])  # one word dropped: tiny is less accurate
        time.sleep(self.speed)
        return TranscriptionResult(text=text, language="en", segments=[TranscriptSegment(0, 1, text)],
                                   duration=10.0, duration_after_vad=9.0 if self.cfg.get("vad") else 10.0,
                                   asr_seconds=self.speed, options={})


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    files: list[str] = cfg["files"]
    refs: list[str] = cfg.get("references") or []
    repeats = max(1, int(cfg.get("repeats", 1)))
    with PeakMemory() as mem:
        t0 = time.perf_counter()
        if os.environ.get("ASRSERVE_BENCH_FAKE"):
            asr = _FakeASR(cfg)
        else:
            from asrserve.inference.model import WhisperASR

            asr = WhisperASR(
                cfg["model"], cfg.get("device", "cpu"), cfg.get("compute_type", "int8"),
                vad_filter=cfg.get("vad", False), batch_size=cfg.get("batch_size", 0),
                beam_size=cfg.get("beam_size", 5), cpu_threads=cfg.get("cpu_threads", 0),
            )
        load_s = time.perf_counter() - t0
        if cfg.get("warmup", True) and files:
            asr.transcribe(files[0])  # first call pays one-off setup costs; not timed

        texts, audio_s, after_vad, asr_s = [], 0.0, 0.0, 0.0
        edits = ref_words = 0
        for i, path in enumerate(files):
            times = []
            result = None
            for _ in range(repeats):
                result = asr.transcribe(path)
                times.append(result.asr_seconds)
            assert result is not None
            texts.append(result.text)
            audio_s += result.duration or 0.0
            after_vad += result.duration_after_vad or result.duration or 0.0
            asr_s += statistics.median(times)
            if i < len(refs):
                e, n = edit_counts(refs[i], result.text)
                edits, ref_words = edits + e, ref_words + n
    out = {
        "ok": True,
        "config": {k: v for k, v in cfg.items() if k not in {"files", "references"}},
        "clips": len(files),
        "load_s": round(load_s, 3),
        "audio_s": round(audio_s, 2),
        "speech_after_vad_s": round(after_vad, 2),
        "asr_s": round(asr_s, 3),
        "rtf": round(asr_s / audio_s, 4) if audio_s else None,
        "x_realtime": round(audio_s / asr_s, 1) if asr_s else None,
        "peak_memory_mb": round(mem.peak_mb, 1) if mem.available else None,
        "model_memory_mb": round(mem.peak_mb - mem.start_mb, 1) if mem.available else None,
        "texts": texts,
    }
    if ref_words:
        out["wer"] = round(edits / ref_words, 4)
        out["ref_words"] = ref_words
    return out


def main() -> None:
    cfg = json.loads(sys.stdin.read())
    if cfg.get("device") == "cuda":
        add_cuda_dll_dirs()
    try:
        result = run(cfg)
    except Exception as exc:  # noqa: BLE001 -- the suite records the failure and moves on
        result = {"ok": False, "config": {k: v for k, v in cfg.items() if k not in {"files", "references"}},
                  "error": f"{type(exc).__name__}: {exc}"}
    print("@@RESULT@@" + json.dumps(result))


if __name__ == "__main__":
    main()

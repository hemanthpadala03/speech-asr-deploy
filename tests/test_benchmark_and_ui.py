import importlib.util
from pathlib import Path

import pytest

from asrserve.inference.model import TranscriptionResult, TranscriptSegment

_spec = importlib.util.spec_from_file_location("benchmark_asr", Path(__file__).parents[1] / "scripts" / "benchmark_asr.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def test_wer():
    assert bench.wer("the cat sat", "the cat sat") == 0.0
    assert bench.wer("the cat sat", "the bat sat") == 1 / 3
    assert bench.wer("Hello, team!", "hello team") == 0.0


def test_ui_run_audio_with_fake_asr(monkeypatch):
    pytest.importorskip("gradio", reason="legacy Gradio demo; install the 'ui' extra to test it")
    from asrserve import ui

    result = TranscriptionResult(
        text="Mike owns the cost data.",
        language="en",
        segments=[TranscriptSegment(start=12.0, end=15.5, text="Mike owns the cost data.", avg_logprob=-0.2)],
        language_probability=0.99,
        duration=30.0,
        duration_after_vad=10.0,
        asr_seconds=1.5,
        options={"model": "base", "device": "cpu", "compute_type": "int8", "vad_filter": True, "batch_size": 0,
                 "beam_size": 5},
    )

    class FakeASR:
        def transcribe(self, path, **kwargs):
            return result

    monkeypatch.setattr(ui, "get_asr", lambda: FakeASR())
    monkeypatch.setattr(ui, "audio_seconds", lambda p: 30.0)
    monkeypatch.setattr(ui, "analyse_transcript", lambda t: ("- summary", [["task", "Mike", "-", "high"]], "llm"))

    html, _summary, _items, perf, raw, files = ui.run_audio("x.wav", True, "Sequential", 8, 5)
    assert "00:12 - 00:15" in html and "Mike owns the cost data." in html
    assert "Silence removed" not in perf and "silence removed: 20.0 s" in perf
    assert "20.0× real time" in perf
    assert '"asr_seconds": 1.5' in raw
    assert files[0].endswith(".srt") and files[1].endswith(".json")

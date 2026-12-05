"""WhisperASR wrapper tests with a fake faster-whisper model (no download, no audio)."""

from types import SimpleNamespace
from typing import ClassVar

import faster_whisper
import pytest

from asrserve.inference.model import VAD_MIN_SILENCE_MS, WhisperASR
from asrserve.inference.postprocess import format_clock, to_json, to_timestamped_text


def _seg(start, end, text):
    return SimpleNamespace(start=start, end=end, text=f" {text}", avg_logprob=-0.21, no_speech_prob=0.01)


class FakeModel:
    calls: ClassVar[list] = []

    def __init__(self, *args, **kwargs):
        self.init_kwargs = kwargs

    def transcribe(self, audio, **kwargs):
        FakeModel.calls.append(("sequential", kwargs))
        info = SimpleNamespace(language="en", language_probability=0.99, duration=60.0, duration_after_vad=42.5)
        return iter([_seg(0.0, 4.2, "Hello team."), _seg(20.0, 25.5, "Mike owns the cost data.")]), info


class FakeBatched:
    def __init__(self, model):
        self.model = model

    def transcribe(self, audio, **kwargs):
        FakeModel.calls.append(("batched", kwargs))
        info = SimpleNamespace(language="en", language_probability=0.98, duration=60.0, duration_after_vad=40.0)
        return iter([_seg(0.0, 4.2, "Hello team.")]), info


@pytest.fixture
def asr(monkeypatch):
    FakeModel.calls = []
    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeModel)
    monkeypatch.setattr(faster_whisper, "BatchedInferencePipeline", FakeBatched)
    return WhisperASR("base", "cpu", "int8", vad_filter=True)


def test_sequential_with_vad_reports_timings_and_silence(asr):
    result = asr.transcribe("meeting.wav")
    mode, kwargs = FakeModel.calls[-1]
    assert mode == "sequential"
    assert kwargs["vad_filter"] is True
    assert kwargs["vad_parameters"] == {"min_silence_duration_ms": VAD_MIN_SILENCE_MS}
    assert result.text == "Hello team. Mike owns the cost data."
    assert result.duration == 60.0 and result.duration_after_vad == 42.5
    assert result.silence_removed == pytest.approx(17.5)
    assert result.asr_seconds is not None and result.rtf is not None
    assert result.options["vad_filter"] is True and result.options["batch_size"] == 0


def test_vad_off_counts_full_duration(asr):
    result = asr.transcribe("meeting.wav", vad_filter=False)
    _, kwargs = FakeModel.calls[-1]
    assert kwargs["vad_filter"] is False and kwargs["vad_parameters"] is None
    assert result.duration_after_vad == 60.0 and result.silence_removed == 0.0


def test_batched_mode_uses_pipeline(asr):
    result = asr.transcribe("meeting.wav", batch_size=8, beam_size=1)
    mode, kwargs = FakeModel.calls[-1]
    assert mode == "batched" and kwargs["batch_size"] == 8 and kwargs["beam_size"] == 1
    assert result.options["batch_size"] == 8 and result.options["vad_filter"] is True


def test_exports(asr):
    result = asr.transcribe("meeting.wav")
    assert format_clock(25.5) == "00:25" and format_clock(3725) == "1:02:05"
    assert to_timestamped_text(result).splitlines()[1] == "[00:20 - 00:25] Mike owns the cost data."
    assert '"duration_after_vad": 42.5' in to_json(result)

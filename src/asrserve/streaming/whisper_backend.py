"""faster-whisper as a LocalAgreement decoder (word timestamps, no VAD, greedy by default)."""

from __future__ import annotations

import numpy as np

from asrserve.streaming.words import Word


class WhisperWordDecoder:
    def __init__(self, model, *, beam_size: int = 1, language: str | None = "en"):
        # ``model`` is a faster_whisper.WhisperModel (e.g. WhisperASR._model).
        self.model = model
        self.beam_size = beam_size
        self.language = language

    def __call__(self, audio: np.ndarray, prompt: str) -> list[Word]:
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=self.beam_size,
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
        )
        words: list[Word] = []
        for seg in segments:
            for w in seg.words or []:
                words.append(Word(float(w.start), float(w.end), w.word))
        return words


def load_whisper(model_size: str = "base.en", compute_type: str = "int8", device: str = "cpu", cpu_threads: int = 0):
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type=compute_type, cpu_threads=cpu_threads)

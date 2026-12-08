"""faster-whisper wrapper.

CTranslate2-backed Whisper inference -- no torch dependency, runs int8 on
CPU fast enough for a demo/interview setting without a GPU.

Two decoding modes:

* sequential (``batch_size=0``): Whisper's own loop. It slides a 30-second
  window over the audio and decodes one window at a time, feeding the previous
  text in as context. Optional voice activity detection (VAD) first cuts out
  silence so no compute is spent on it.
* batched (``batch_size>0``): ``BatchedInferencePipeline``. Silero VAD splits
  the audio into speech chunks of up to 30 s, and several chunks are decoded
  together in one batch. Faster on long audio, at the cost of not carrying
  text context from one chunk to the next.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any

from asrserve.config import Settings, get_settings

# Treat pauses longer than this as silence to remove (Silero VAD default is 2000 ms,
# which keeps most meeting pauses; 500 ms trims them).
VAD_MIN_SILENCE_MS = 500


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    words: list[tuple[float, float, str]] | None = None  # only with word_timestamps=True


@dataclass
class TranscriptionResult:
    text: str
    language: str
    segments: list[TranscriptSegment] = field(default_factory=list)
    language_probability: float | None = None
    duration: float | None = None  # seconds of audio received
    duration_after_vad: float | None = None  # seconds left after silence removal
    asr_seconds: float | None = None  # wall-clock decode time
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def rtf(self) -> float | None:
        """Real-time factor: processing seconds per second of audio (lower is faster)."""
        if not self.duration or self.asr_seconds is None:
            return None
        return self.asr_seconds / self.duration

    @property
    def silence_removed(self) -> float | None:
        if self.duration is None or self.duration_after_vad is None:
            return None
        return max(self.duration - self.duration_after_vad, 0.0)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["rtf"] = self.rtf
        d["silence_removed"] = self.silence_removed
        return d


class WhisperASR:
    def __init__(
        self,
        model_size: str,
        device: str,
        compute_type: str,
        *,
        vad_filter: bool = True,
        batch_size: int = 0,
        beam_size: int = 5,
        cpu_threads: int = 0,
    ):
        from faster_whisper import WhisperModel

        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.vad_filter = vad_filter
        self.batch_size = batch_size
        self.beam_size = beam_size
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type, cpu_threads=cpu_threads)
        self._batched = None

    def _pipeline(self):
        if self._batched is None:
            from faster_whisper import BatchedInferencePipeline

            self._batched = BatchedInferencePipeline(model=self._model)
        return self._batched

    def transcribe(
        self,
        audio_path: str,
        *,
        vad_filter: bool | None = None,
        batch_size: int | None = None,
        beam_size: int | None = None,
        word_timestamps: bool = False,
    ) -> TranscriptionResult:
        vad = self.vad_filter if vad_filter is None else vad_filter
        batch = self.batch_size if batch_size is None else batch_size
        beam = self.beam_size if beam_size is None else beam_size
        vad_params = {"min_silence_duration_ms": VAD_MIN_SILENCE_MS}

        t0 = time.perf_counter()
        if batch > 0:
            # The batched pipeline always uses VAD to cut the audio into chunks.
            segments, info = self._pipeline().transcribe(
                audio_path, batch_size=batch, beam_size=beam, vad_parameters=vad_params,
                word_timestamps=word_timestamps,
            )
            vad = True
        else:
            segments, info = self._model.transcribe(
                audio_path, beam_size=beam, vad_filter=vad, vad_parameters=vad_params if vad else None,
                word_timestamps=word_timestamps,
            )
        # `segments` is a lazy generator: decoding happens while we iterate.
        seg_list = [
            TranscriptSegment(
                start=round(s.start, 2),
                end=round(s.end, 2),
                text=s.text.strip(),
                avg_logprob=round(s.avg_logprob, 3),
                no_speech_prob=round(s.no_speech_prob, 3),
                words=[(round(w.start, 2), round(w.end, 2), w.word) for w in s.words] if word_timestamps and s.words else None,
            )
            for s in segments
        ]
        elapsed = time.perf_counter() - t0

        full_text = " ".join(s.text for s in seg_list).strip()
        return TranscriptionResult(
            text=full_text,
            language=info.language,
            segments=seg_list,
            language_probability=round(info.language_probability, 3),
            duration=round(info.duration, 2),
            duration_after_vad=round(info.duration_after_vad, 2) if vad else round(info.duration, 2),
            asr_seconds=round(elapsed, 2),
            options={
                "model": self.model_size,
                "device": self.device,
                "compute_type": self.compute_type,
                "vad_filter": vad,
                "batch_size": batch,
                "beam_size": beam,
                "word_timestamps": word_timestamps,
            },
        )


# Whisper sizes the app offers. Rough CPU numbers (int8) to show in the UI;
# speed is relative to `base` measured on a laptop CPU.
MODEL_INFO: dict[str, dict[str, Any]] = {
    "tiny": {"params": "39M", "download_mb": 75, "speed": "about 2x faster than base", "accuracy": "lowest"},
    "base": {"params": "74M", "download_mb": 145, "speed": "reference", "accuracy": "ok for clear speech"},
    "small": {"params": "244M", "download_mb": 485, "speed": "about 3x slower than base", "accuracy": "good"},
    "medium": {"params": "769M", "download_mb": 1530, "speed": "about 8x slower than base", "accuracy": "very good"},
    "large-v3-turbo": {"params": "809M", "download_mb": 1620, "speed": "about 6x slower than base", "accuracy": "best here"},
}


_MAX_LOADED = 2
_loaded: OrderedDict[str, WhisperASR] = OrderedDict()
_load_lock = threading.Lock()


def get_asr_model(model_size: str) -> WhisperASR:
    """Load a Whisper size once and keep it in memory (a small LRU cache).

    Keeps at most two sizes loaded: the default plus one the user switched to.
    Loading a third evicts the least recently used one, so RAM stays bounded
    (``medium`` alone is about 1 GB in int8). The lock stops two requests from
    loading the same model twice.
    """
    with _load_lock:
        if model_size in _loaded:
            _loaded.move_to_end(model_size)
            return _loaded[model_size]
        settings: Settings = get_settings()
        asr = WhisperASR(
            model_size,
            settings.asr_device,
            settings.asr_compute_type,
            vad_filter=settings.asr_vad_filter,
            batch_size=settings.asr_batch_size,
            beam_size=settings.asr_beam_size,
            cpu_threads=settings.asr_cpu_threads,
        )
        _loaded[model_size] = asr
        while len(_loaded) > _MAX_LOADED:
            _loaded.popitem(last=False)
        return asr


def get_asr() -> WhisperASR:
    """The default model from settings (ASR_MODEL_SIZE)."""
    return get_asr_model(get_settings().asr_model_size)


def loaded_models() -> list[str]:
    """Sizes currently in memory, most recently used last. Never triggers a load."""
    return list(_loaded)

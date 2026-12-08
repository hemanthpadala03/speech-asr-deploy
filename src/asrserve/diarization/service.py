"""One shared diarizer for the web app (models load once, calls are serialised)."""

from __future__ import annotations

import threading
from functools import lru_cache

from asrserve.config import get_settings

_lock = threading.Lock()


def available() -> bool:
    if not get_settings().diarization_enabled:
        return False
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def get_diarizer():
    from asrserve.diarization.engine import Diarizer

    s = get_settings()
    return Diarizer(s.diarization_models_dir, embedding=s.diarization_embedding, threshold=s.diarization_threshold)


def diarize_file(path: str, num_speakers: int = 0):
    """Decode any audio file to 16 kHz mono and diarize it. Returns a DiarizationResult."""
    from faster_whisper import decode_audio

    audio = decode_audio(path, sampling_rate=16000)
    with _lock:
        return get_diarizer().diarize(audio, num_speakers)

"""sherpa-onnx speaker diarization with automatic model download (from GitHub releases)."""

from __future__ import annotations

import tarfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from asrserve.diarization.turns import Turn

_REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEGMENTATION = {
    "pyannote-3.0": (f"{_REL}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
                     "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"),
}
EMBEDDINGS = {
    # English, trained on VoxCeleb / NeMo speaker data
    "titanet-small": f"{_REL}/speaker-recongition-models/nemo_en_titanet_small.onnx",
    "titanet-large": f"{_REL}/speaker-recongition-models/nemo_en_titanet_large.onnx",
    "wespeaker-resnet34": f"{_REL}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx",
    "wespeaker-campplus": f"{_REL}/speaker-recongition-models/wespeaker_en_voxceleb_CAM++.onnx",
}


def _extract(tf: tarfile.TarFile, dest) -> None:
    try:
        tf.extractall(dest, filter="data")
    except TypeError:  # Python < 3.11.4 has no extraction filters
        tf.extractall(dest)


def ensure_model(models_dir: Path, url: str, inner: str | None = None) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    name = url.rsplit("/", 1)[1]
    if inner:  # archive
        target = models_dir / inner
        if not target.exists():
            archive = models_dir / name
            urllib.request.urlretrieve(url, archive)
            with tarfile.open(archive) as tf:
                _extract(tf, models_dir)
            archive.unlink(missing_ok=True)
        return target
    target = models_dir / name
    if not target.exists():
        urllib.request.urlretrieve(url, target)
    return target


@dataclass
class DiarizationResult:
    turns: list[Turn]
    seconds: float
    duration: float
    num_speakers: int

    @property
    def rtf(self) -> float:
        return self.seconds / self.duration if self.duration else 0.0


class Diarizer:
    def __init__(
        self,
        models_dir: str | Path = "models/diarization",
        *,
        embedding: str = "titanet-small",
        threshold: float = 0.5,
        min_duration_on: float = 0.3,
        min_duration_off: float = 0.5,
        num_threads: int = 2,
    ):
        import sherpa_onnx

        self._sherpa = sherpa_onnx
        d = Path(models_dir)
        seg_url, seg_inner = SEGMENTATION["pyannote-3.0"]
        self.segmentation_path = str(ensure_model(d, seg_url, seg_inner))
        self.embedding_name = embedding
        self.embedding_path = str(ensure_model(d, EMBEDDINGS[embedding]))
        self.threshold = threshold
        self.min_duration_on = min_duration_on
        self.min_duration_off = min_duration_off
        self.num_threads = num_threads
        self._cache: dict[tuple[int, float], object] = {}

    def _engine(self, num_speakers: int, threshold: float):
        key = (num_speakers, threshold)
        if key not in self._cache:
            s = self._sherpa
            cfg = s.OfflineSpeakerDiarizationConfig(
                segmentation=s.OfflineSpeakerSegmentationModelConfig(
                    pyannote=s.OfflineSpeakerSegmentationPyannoteModelConfig(model=self.segmentation_path),
                    num_threads=self.num_threads,
                ),
                embedding=s.SpeakerEmbeddingExtractorConfig(model=self.embedding_path, num_threads=self.num_threads),
                clustering=s.FastClusteringConfig(num_clusters=num_speakers if num_speakers > 0 else -1, threshold=threshold),
                min_duration_on=self.min_duration_on,
                min_duration_off=self.min_duration_off,
            )
            if not cfg.validate():
                raise RuntimeError("invalid sherpa-onnx diarization config")
            if len(self._cache) > 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = s.OfflineSpeakerDiarization(cfg)
        return self._cache[key]

    def diarize(self, audio: np.ndarray, num_speakers: int = 0, threshold: float | None = None) -> DiarizationResult:
        """``audio``: 16 kHz mono float32. ``num_speakers`` 0 = estimate it, using the clustering
        distance ``threshold`` (defaults to the one given at construction)."""
        engine = self._engine(num_speakers, self.threshold if threshold is None else threshold)
        t0 = time.perf_counter()
        segments = engine.process(np.ascontiguousarray(audio, dtype=np.float32)).sort_by_start_time()
        elapsed = time.perf_counter() - t0
        turns = [Turn(float(s.start), float(s.end), f"spk{s.speaker}") for s in segments]
        return DiarizationResult(turns, elapsed, audio.size / 16000, len({t.speaker for t in turns}))

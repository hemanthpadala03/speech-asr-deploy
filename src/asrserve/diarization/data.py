"""Test data for diarization: LibriSpeech speakers (for synthetic conversations) and AMI meetings.

Both are downloaded on first use into a cache folder:
  * LibriSpeech test-clean (OpenSLR 12, CC BY 4.0, 346 MB): 40 speakers, read English.
  * AMI Meeting Corpus, Mix-Headset recordings (CC BY 4.0, ~30-60 MB per meeting), with the
    community reference labels from github.com/pyannote/AMI-diarization-setup
    ("only_words" RTTMs, built from the word-level forced alignment, plus UEM files).
"""

from __future__ import annotations

import random
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from asrserve.diarization.synth import Utterance
from asrserve.diarization.turns import Turn, read_rttm

LIBRI_URLS = [
    "https://www.openslr.org/resources/12/{subset}.tar.gz",
    "https://us.openslr.org/resources/12/{subset}.tar.gz",
    "https://openslr.elda.org/resources/12/{subset}.tar.gz",
]
AMI_AUDIO = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav"
AMI_SETUP = "https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main"
# One meeting from each AMI test scenario first, so a small --ami N still covers all four sites.
AMI_TEST = [
    "ES2004a", "IS1009a", "TS3003a", "EN2002a",
    "ES2004b", "IS1009b", "TS3003b", "EN2002b",
    "ES2004c", "IS1009c", "TS3003c", "EN2002c",
    "ES2004d", "IS1009d", "TS3003d", "EN2002d",
]


def _extract(tf: tarfile.TarFile, dest) -> None:
    try:
        tf.extractall(dest, filter="data")
    except TypeError:  # Python < 3.11.4 has no extraction filters
        tf.extractall(dest)


def _download(urls: list[str], target: Path) -> Path:
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for url in urls:
        try:
            print(f"  downloading {url}", flush=True)
            tmp = target.with_suffix(target.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(target)
            return target
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            last = exc
    raise RuntimeError(f"could not download {target.name}: {last}")


def librispeech_root(cache: Path, subset: str = "test-clean") -> Path:
    root = cache / "LibriSpeech" / subset
    if root.exists():
        return root
    archive = _download([u.format(subset=subset) for u in LIBRI_URLS], cache / f"{subset}.tar.gz")
    print(f"  extracting {archive.name}", flush=True)
    with tarfile.open(archive) as tf:
        _extract(tf, cache)
    return root


def librispeech_pool(
    cache: Path,
    *,
    subset: str = "test-clean",
    per_speaker: int = 10,
    min_sec: float = 3.0,
    max_sec: float = 12.0,
    seed: int = 0,
) -> dict[str, list[Utterance]]:
    """speaker id -> up to ``per_speaker`` utterances of ``min_sec``-``max_sec`` seconds."""
    import soundfile as sf

    root = librispeech_root(Path(cache), subset)
    rng = random.Random(seed)
    pool: dict[str, list[Utterance]] = {}
    for spk_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        cands: list[tuple[Path, str]] = []
        for trans in sorted(spk_dir.glob("*/*.trans.txt")):
            for line in trans.read_text(encoding="utf-8").splitlines():
                uid, _, text = line.partition(" ")
                cands.append((trans.parent / f"{uid}.flac", text))
        rng.shuffle(cands)
        utts = []
        for path, text in cands:
            info = sf.info(str(path))
            if min_sec <= info.duration <= max_sec:
                audio, _ = sf.read(str(path), dtype="float32")
                utts.append(Utterance(spk_dir.name, audio, text))
            if len(utts) >= per_speaker:
                break
        pool[spk_dir.name] = utts
    return pool


@dataclass
class Meeting:
    id: str
    audio: np.ndarray
    turns: list[Turn]
    uem: tuple[float, float] | None

    @property
    def num_speakers(self) -> int:
        return len({t.speaker for t in self.turns})


def ami_meeting(cache: Path, meeting: str, split: str = "test") -> Meeting:
    import soundfile as sf

    cache = Path(cache) / "ami"
    wav = _download([AMI_AUDIO.format(m=meeting)], cache / f"{meeting}.Mix-Headset.wav")
    rttm = _download([f"{AMI_SETUP}/only_words/rttms/{split}/{meeting}.rttm"], cache / f"{meeting}.rttm")
    uem_file = _download([f"{AMI_SETUP}/uems/{split}/{meeting}.uem"], cache / f"{meeting}.uem")
    audio, sr = sf.read(str(wav), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly

        audio = resample_poly(audio, 16000, sr).astype(np.float32)
    uem = None
    parts = uem_file.read_text(encoding="utf-8").split()
    if len(parts) >= 4:
        uem = (float(parts[2]), float(parts[3]))
    return Meeting(meeting, audio, read_rttm(rttm, meeting), uem)

"""Download everything the speech benchmarks need, up front, and print what was fetched.

Total about 2.5 GB on a fresh machine; files already present are skipped.
Run: python scripts/prefetch_all.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CACHE = ROOT / "data" / "bench_cache" / "diarization"
MODELS = ROOT / "models" / "diarization"


def size_of(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / 1e6
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def step(name: str, fn, tries: int = 3) -> None:
    for attempt in range(1, tries + 1):
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {name} ...", flush=True)
        try:
            fn()
            print(f"[{time.strftime('%H:%M:%S')}]   ok ({time.time() - t0:.0f} s)", flush=True)
            return
        except Exception as exc:  # noqa: BLE001 - keep going, report at the end
            print(f"[{time.strftime('%H:%M:%S')}]   attempt {attempt} failed: {exc!r}", flush=True)
    FAILED.append(name)


FAILED: list[str] = []


def main() -> None:
    import socket

    socket.setdefaulttimeout(60)  # a stalled connection fails after 60 s and is retried
    from faster_whisper.utils import download_model

    step("Whisper base.en (~145 MB)", lambda: download_model("base.en"))
    step("Whisper small.en (~485 MB)", lambda: download_model("small.en"))

    def emformer():
        from asrserve.streaming.emformer import EmformerStreamer

        EmformerStreamer()

    step("Emformer RNN-T (torchaudio)", emformer)

    from asrserve.diarization.data import AMI_TEST, ami_meeting, librispeech_root
    from asrserve.diarization.engine import EMBEDDINGS, SEGMENTATION, ensure_model

    url, inner = SEGMENTATION["pyannote-3.0"]
    step("pyannote segmentation-3.0 (6 MB)", lambda: ensure_model(MODELS, url, inner))
    for name, u in EMBEDDINGS.items():
        step(f"speaker embedding {name}", lambda u=u: ensure_model(MODELS, u))
    step("LibriSpeech test-clean (346 MB)", lambda: librispeech_root(CACHE))
    for m in AMI_TEST:
        step(f"AMI {m}", lambda m=m: ami_meeting(CACHE, m))

    print()
    print(f"diarization models: {size_of(MODELS):.0f} MB, LibriSpeech + AMI: {size_of(CACHE):.0f} MB")
    if FAILED:
        print("FAILED (run this script again to retry only these):", ", ".join(FAILED))
    else:
        print("Everything downloaded.")


if __name__ == "__main__":
    main()

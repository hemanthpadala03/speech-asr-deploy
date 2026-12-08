"""Streaming ASR benchmark: latency vs accuracy on LibriSpeech clips.

Compares
  * Whisper offline (whole clip at once) -- the accuracy reference,
  * Whisper + LocalAgreement-2 streaming at several chunk sizes,
  * Emformer RNN-T, a model trained for streaming (needs torch + torchaudio).

Every clip is replayed in simulated real time (see asrserve.streaming.simulate),
so a configuration slower than real time shows growing delays, as it would live.

    python scripts/streaming_bench.py                     # all configs, 73 clips
    python scripts/streaming_bench.py --limit 10 --skip-emformer
Results: benchmarks/streaming/results.json and RESULTS.md, chart in docs/images/.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asrserve.bench.datasets import load_librispeech_dummy  # noqa: E402
from asrserve.bench.metrics import cpu_name, edit_counts  # noqa: E402
from asrserve.streaming.local_agreement import LocalAgreementStreamer  # noqa: E402
from asrserve.streaming.simulate import simulate, summarize_lags  # noqa: E402

OUT = ROOT / "benchmarks" / "streaming"
CHART = ROOT / "docs" / "images" / "streaming_latency_wer.png"


def load_audio(path: str) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        # LibriSpeech is 16 kHz already; simple linear resample as a fallback.
        n = int(round(audio.size * 16000 / sr))
        audio = np.interp(np.linspace(0, audio.size - 1, n), np.arange(audio.size), audio).astype(np.float32)
    return audio


def run_config(name: str, make_streamer, clips, chunk_sec: float | None, log) -> dict:
    edits = ref_words = 0
    lags: list[float] = []
    finalize, first, compute, dur = [], [], 0.0, 0.0
    failed = 0
    examples = []
    for i, clip in enumerate(clips, 1):
        audio = clip["audio"]
        try:
            if chunk_sec is None:  # offline
                t0 = time.perf_counter()
                text = make_streamer()(audio)
                dt = time.perf_counter() - t0
                compute += dt
                dur += audio.size / 16000
                finalize.append(dt)
            else:
                s = make_streamer()
                run = simulate(s, audio, chunk_sec)
                text = run.text
                compute += run.compute_sec
                dur += run.duration
                lags += run.word_lags
                finalize.append(run.finalize_lag)
                if run.first_partial_sec is not None:
                    first.append(run.first_partial_sec)
        except Exception:
            failed += 1
            log(f"   clip {clip['id']} failed:\n{traceback.format_exc(limit=2)}")
            text = ""
        e, n = edit_counts(clip["text"], text)
        edits += e
        ref_words += n
        if len(examples) < 3:
            examples.append({"id": clip["id"], "reference": clip["text"], "hypothesis": text})
        if i % 10 == 0:
            log(f"   {name}: {i}/{len(clips)} clips, WER so far {edits / max(ref_words, 1):.3f}")
    return {
        "name": name,
        "chunk_sec": chunk_sec,
        "clips": len(clips),
        "failed": failed,
        "wer": round(edits / max(ref_words, 1), 4),
        "rtf": round(compute / dur, 3) if dur else None,
        "word_lag": summarize_lags(lags),
        "finalize_lag": summarize_lags(finalize),
        "first_partial": summarize_lags(first),
        "examples": examples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="base.en", help="Whisper size for the streaming runs")
    ap.add_argument("--chunks", default="0.5,1.0,2.0")
    ap.add_argument("--extra-model", default="small.en", help="one more Whisper size at 1.0 s ('' to skip)")
    ap.add_argument("--skip-emformer", action="store_true")
    args = ap.parse_args()

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    items = load_librispeech_dummy(ROOT / "data" / "bench_cache" / "librispeech_dummy", limit=args.limit)
    clips = [{**it, "audio": load_audio(it["path"])} for it in items]
    total = sum(c["audio"].size for c in clips) / 16000
    log(f"{len(clips)} clips, {total / 60:.1f} min of audio")

    from asrserve.streaming.whisper_backend import WhisperWordDecoder, load_whisper

    results = []
    models = [args.model] + ([args.extra_model] if args.extra_model else [])
    for size in models:
        log(f"loading Whisper {size} (int8, CPU)")
        model = load_whisper(size)
        decoder = WhisperWordDecoder(model, beam_size=1)
        # warm-up so the first clip doesn't pay one-off costs
        decoder(np.zeros(16000, dtype=np.float32), "")

        def offline(audio, dec=decoder):
            return " ".join(w.text.strip() for w in dec(audio, ""))

        log(f"-- Whisper {size} offline")
        results.append(run_config(f"Whisper {size} offline", lambda: offline, clips, None, log))
        chunks = [float(c) for c in args.chunks.split(",")] if size == args.model else [1.0]
        for c in chunks:
            log(f"-- Whisper {size} LocalAgreement-2, {c} s chunks")
            results.append(run_config(f"Whisper {size} streaming {c:g} s", lambda d=decoder: LocalAgreementStreamer(d), clips, c, log))
        del model

    if not args.skip_emformer:
        try:
            from asrserve.streaming.emformer import EmformerStreamer

            log("-- Emformer RNN-T (torchaudio), 160 ms segments")
            probe = EmformerStreamer()
            results.append(run_config("Emformer RNN-T streaming 0.16 s", lambda: EmformerStreamer(), clips, probe.chunk_sec, log))
        except Exception as exc:  # torch/torchaudio missing or API changed
            log(f"Emformer skipped: {exc!r}")
            results.append({"name": "Emformer RNN-T streaming 0.16 s", "skipped": repr(exc)})

    OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "date": time.strftime("%Y-%m-%d"),
        "cpu": cpu_name(),
        "python": platform.python_version(),
        "clips": len(clips),
        "audio_minutes": round(total / 60, 2),
        "dataset": "LibriSpeech (hf-internal-testing/librispeech_asr_dummy, clean, 73 clips)",
        "decoding": "Whisper int8 on CPU, greedy (beam 1), word timestamps; LocalAgreement-2, buffer trimmed at 15 s",
    }
    payload = json.dumps({"meta": meta, "results": results}, indent=2)
    (OUT / "results.json").write_text(payload, encoding="utf-8")
    (ROOT / "src" / "asrserve" / "web" / "static" / "streaming.json").write_text(payload, encoding="utf-8")  # Benchmarks page
    write_markdown(meta, results)
    try:
        chart(results)
    except Exception as exc:
        log(f"chart skipped: {exc!r}")
    log("done -> benchmarks/streaming/RESULTS.md")


def write_markdown(meta: dict, results: list[dict]) -> None:
    rows = ["| Configuration | WER | Median word lag (s) | p90 word lag (s) | Final transcript after end (s) | RTF |",
            "|---|---|---|---|---|---|"]
    for r in results:
        if r.get("skipped"):
            rows.append(f"| {r['name']} | skipped | | | | |")
            continue
        wl = r["word_lag"]
        rows.append(f"| {r['name']} | {r['wer']:.1%} | {wl['median'] if wl['median'] is not None else '-'} | "
                    f"{wl['p90'] if wl['p90'] is not None else '-'} | {r['finalize_lag']['median']} | {r['rtf']} |")
    text = (f"# Streaming ASR benchmark\n\n{meta['clips']} clips ({meta['audio_minutes']} min), {meta['dataset']}.\n"
            f"Machine: {meta['cpu']}. {meta['decoding']}.\n\n" + "\n".join(rows) + "\n\n"
            "Word lag = time from the end of a word in the audio until it was committed (final), measured in "
            "simulated real time. Offline rows have no word lag: the whole clip must be recorded first.\n")
    (OUT / "RESULTS.md").write_text(text, encoding="utf-8")


def chart(results: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for r in results:
        if r.get("skipped") or r["word_lag"]["median"] is None:
            continue
        color = "#d97706" if r["name"].startswith("Emformer") else ("#2563eb" if "small" not in r["name"] else "#7c3aed")
        ax.scatter(r["word_lag"]["median"], r["wer"] * 100, s=60, color=color, zorder=3)
        ax.annotate(r["name"].replace(" streaming", ""), (r["word_lag"]["median"], r["wer"] * 100),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    for r in results:
        if not r.get("skipped") and r["chunk_sec"] is None:
            ax.axhline(r["wer"] * 100, color="#94a3b8", lw=1, ls="--")
            ax.text(ax.get_xlim()[1], r["wer"] * 100, f" {r['name']}", va="bottom", ha="right", fontsize=7, color="#64748b")
    ax.set_xlabel("Median word lag (s)  - lower is more live")
    ax.set_ylabel("WER (%)  - lower is better")
    ax.set_title("Streaming ASR: latency vs accuracy", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    CHART.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART)


if __name__ == "__main__":
    main()

"""Benchmark Whisper decoding settings on your own machine.

Runs the same audio through several configurations and records how long each
takes, how much silence VAD removed, and how much the transcript changes
against the original setup (sequential, no VAD, beam 5).

    python scripts/benchmark_asr.py path/to/meeting.wav
    python scripts/benchmark_asr.py a.wav b.mp3 --model small --repeats 3
    python scripts/benchmark_asr.py talk.wav --reference talk_reference.txt   # adds true WER

Results go to benchmarks/results.csv (appended) and benchmarks/RESULTS.md.
Numbers depend on the CPU, so the machine is recorded with every run.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import platform
import re
import statistics
import sys
import time
from pathlib import Path

from asrserve.inference.model import WhisperASR

CONFIGS = [
    # name, vad, batch_size, beam_size
    ("baseline: sequential, no VAD, beam 5", False, 0, 5),
    ("sequential + VAD, beam 5", True, 0, 5),
    ("batched x8 + VAD, beam 5", True, 8, 5),
    ("batched x8 + VAD, beam 1", True, 8, 1),
]


def words(text: str) -> list[str]:
    return re.sub(r"[^\w\s']", " ", text.lower()).split()


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate = (substitutions + deletions + insertions) / reference words."""
    r, h = words(reference), words(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1] / len(r)


def cpu_name() -> str:
    name = platform.processor() or platform.machine()
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="+", help="audio files to transcribe")
    ap.add_argument("--model", default="base", help="tiny, base, small, medium, large-v3 ...")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--repeats", type=int, default=2, help="timed runs per config (after one warm-up)")
    ap.add_argument("--reference", help="text file with the correct transcript of the (first) audio file")
    ap.add_argument("--out", default="benchmarks")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    machine = f"{cpu_name()} · {os.cpu_count()} logical cores · {platform.system()} {platform.release()}"
    reference = Path(args.reference).read_text(encoding="utf-8") if args.reference else None

    t0 = time.perf_counter()
    asr = WhisperASR(args.model, args.device, args.compute_type)
    load_s = time.perf_counter() - t0
    print(f"Machine: {machine}\nModel {args.model} ({args.compute_type}, {args.device}) loaded in {load_s:.1f} s\n")

    rows = []
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    for audio in args.audio:
        asr.transcribe(audio, vad_filter=False)  # warm-up: first call pays one-off costs
        baseline_text = None
        for name, vad, batch, beam in CONFIGS:
            times, result = [], None
            for _ in range(args.repeats):
                result = asr.transcribe(audio, vad_filter=vad, batch_size=batch, beam_size=beam)
                times.append(result.asr_seconds)
            asr_s = statistics.median(times)
            if baseline_text is None:
                baseline_text = result.text
            row = {
                "timestamp": stamp,
                "machine": machine,
                "audio": Path(audio).name,
                "model": args.model,
                "compute_type": args.compute_type,
                "config": name,
                "audio_s": result.duration,
                "speech_after_vad_s": result.duration_after_vad,
                "silence_removed_pct": round(100 * (result.silence_removed or 0) / result.duration, 1),
                "asr_s_median": round(asr_s, 2),
                "rtf": round(asr_s / result.duration, 3),
                "x_realtime": round(result.duration / asr_s, 1),
                "segments": len(result.segments),
                "change_vs_baseline_pct": round(100 * wer(baseline_text, result.text), 1),
                "wer_vs_reference_pct": round(100 * wer(reference, result.text), 1)
                if reference and audio == args.audio[0]
                else "",
            }
            rows.append(row)
            print(f"{row['audio']:<28} {name:<40} {row['asr_s_median']:>7.2f} s  RTF {row['rtf']:<6} "
                  f"{row['x_realtime']:>5}x  change {row['change_vs_baseline_pct']}%")

    csv_path = out / "results.csv"
    new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)

    md = [f"# ASR benchmark ({stamp})", "", f"Machine: {machine}  ", (f"Model: `{args.model}` ({args.compute_type}, "
           f"{args.device}), loaded in {load_s:.1f} s. Median of {args.repeats} runs after a warm-up."), "",
          "| Audio | Config | Audio (s) | Silence removed | Time (s) | RTF | × real time | Change vs baseline |"
          + (" WER vs reference |" if reference else ""),
          "| --- | --- | --- | --- | --- | --- | --- | --- |" + (" --- |" if reference else "")]
    for r in rows:
        md.append(f"| {r['audio']} | {r['config']} | {r['audio_s']} | {r['silence_removed_pct']}% | {r['asr_s_median']} "
                  f"| {r['rtf']} | {r['x_realtime']}× | {r['change_vs_baseline_pct']}% |"
                  + (f" {r['wer_vs_reference_pct']}% |" if reference else ""))
    md += ["", ("RTF = processing time / audio length (lower is faster). 'Change vs baseline' is the word error "
           "rate of each transcript measured against the baseline transcript, i.e. how much the faster settings "
           "alter the output; it is not accuracy against a human reference.")]
    (out / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {csv_path} and {out / 'RESULTS.md'}")


if __name__ == "__main__":
    main()

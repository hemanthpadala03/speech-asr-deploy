"""Speaker diarization benchmark: who spoke when, and who said what.

1. Synthetic conversations from LibriSpeech test-clean (40 speakers). Speakers are split in
   half: conversations from the dev half tune the clustering threshold (the only knob for
   an unknown number of speakers), conversations from the other half are the test set.
   Reported: DER (missed speech + false alarm + speaker confusion, no collar, overlap
   scored) with the true number of speakers given ("oracle k") and estimated.
2. Sweeps on the test half: amount of overlapping speech, background noise (SNR).
3. Who said what: Whisper transcribes the conversations with word timestamps, the words are
   attributed to speakers, and cpWER (concatenated minimum-permutation WER, the CHiME-6
   meeting metric) is compared for segment-level vs word-level attribution, with oracle
   and system diarization.
4. Real meetings: AMI Mix-Headset (far-field-ish mix of headset mics, 3-5 speakers, lots of
   overlap), standard "only_words" references, scored inside the UEM, collar 0 and 0.25 s.

Writes benchmarks/diarization/{results.json,RESULTS.md}, docs/images/diarization_der.png and
src/asrserve/web/static/diarization.json. Run: python scripts/diarization_bench.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asrserve.bench.metrics import cpu_name, edit_counts
from asrserve.diarization import (
    assign_speakers,
    cpwer,
    der,
    split_by_speaker,
)
from asrserve.diarization.data import (
    AMI_TEST,
    ami_meeting,
    librispeech_pool,
)
from asrserve.diarization.engine import Diarizer
from asrserve.diarization.synth import SR, make_conversation

OUT = ROOT / "benchmarks" / "diarization"
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def mean(xs):
    xs = list(xs)
    return float(statistics.fmean(xs)) if xs else float("nan")


def pooled(rows: list[dict]) -> dict:
    """DER pooled over files: total error time / total reference speech (the standard way)."""
    speech = sum(r["speech"] for r in rows)
    out = {k: sum(r[k] * r["speech"] for r in rows) / speech for k in ("der", "miss", "false_alarm", "confusion")}
    out["files"] = len(rows)
    out["speaker_count_correct"] = mean(r["found"] == r["true"] for r in rows)
    out["rtf"] = mean(r["rtf"] for r in rows)
    return out


def score(diarizer: Diarizer, conv, k: int, thr: float | None = None, uem=None, collar=0.0) -> dict:
    res = diarizer.diarize(conv.audio, k, thr)
    m = der(conv.turns, res.turns, collar=collar, uem=uem)
    return {**m, "found": res.num_speakers, "true": len({t.speaker for t in conv.turns}), "rtf": res.rtf}


def conversations(pool, speakers, *, counts, per_count, overlap, snr=None, seed0=0, max_overlap=2.0):
    sub = {s: pool[s] for s in speakers}
    convs = []
    for ns in counts:
        for i in range(per_count):
            seed = seed0 + 1000 * ns + i
            convs.append(make_conversation(
                sub, num_speakers=ns, num_turns=max(12, 3 * ns), overlap_prob=overlap,
                max_overlap_sec=max_overlap, snr_db=snr, seed=seed, conv_id=f"n{ns}_s{seed}",
            ))
    return convs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "data" / "bench_cache" / "diarization"))
    ap.add_argument("--models-dir", default=str(ROOT / "models" / "diarization"))
    ap.add_argument("--embeddings", default="titanet-small,titanet-large,wespeaker-resnet34,wespeaker-campplus")
    ap.add_argument("--per-count", type=int, default=8, help="test conversations per speaker count")
    ap.add_argument("--ami", type=int, default=16, help="AMI test meetings (0 to skip; 16 = the full test set)")
    ap.add_argument("--ami-all-embeddings", action="store_true", help="run every embedding model on AMI, not only the one selected on dev")
    ap.add_argument("--asr", default="base.en", help="Whisper size for the cpWER part ('' to skip)")
    ap.add_argument("--threads", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    per = 2 if args.quick else args.per_count
    embeddings = args.embeddings.split(",")
    meta = {
        "cpu": cpu_name(), "python": platform.python_version(), "threads": args.threads,
        "date": time.strftime("%Y-%m-%d"), "per_count": per,
    }
    results: dict = {"meta": meta}

    log("loading LibriSpeech test-clean speakers")
    pool = librispeech_pool(cache, per_speaker=10)
    speakers = sorted(s for s, u in pool.items() if len(u) >= 4)
    dev_spk, test_spk = speakers[0::2], speakers[1::2]
    meta["speakers"] = {"dev": len(dev_spk), "test": len(test_spk)}
    log(f"{len(speakers)} speakers: {len(dev_spk)} dev / {len(test_spk)} test")

    counts = [n for n in (2, 3, 4, 5, 6) if n <= min(len(dev_spk), len(test_spk))]
    dev = conversations(pool, dev_spk, counts=counts[:4], per_count=2 if args.quick else 4, overlap=0.2, seed0=1)
    test = conversations(pool, test_spk, counts=counts, per_count=per, overlap=0.2, seed0=2)
    meta["dev_conversations"] = len(dev)
    meta["test_conversations"] = len(test)
    meta["test_minutes"] = round(sum(c.duration for c in test) / 60, 1)
    meta["test_overlap_share"] = round(mean(c.overlap_ratio for c in test), 3)

    # 1. threshold tuning on dev, then test with oracle and estimated k
    results["embeddings"] = {}
    diarizers = {}
    for emb in embeddings:
        log(f"[{emb}] loading")
        d = Diarizer(args.models_dir, embedding=emb, num_threads=args.threads)
        diarizers[emb] = d
        sweep = {}
        for thr in THRESHOLDS:
            rows = [score(d, c, 0, thr) for c in dev]
            sweep[thr] = pooled(rows)
            log(f"[{emb}] dev thr={thr}: DER {sweep[thr]['der']:.3f}, count right {sweep[thr]['speaker_count_correct']:.2f}")
        best_thr = min(sweep, key=lambda t: sweep[t]["der"])
        rows_oracle = [score(d, c, len(c.speakers)) for c in test]
        rows_est = [score(d, c, 0, best_thr) for c in test]
        by_n = {}
        for n in counts:
            o = [r for r, c in zip(rows_oracle, test, strict=True) if len(c.speakers) == n]
            e = [r for r, c in zip(rows_est, test, strict=True) if len(c.speakers) == n]
            by_n[n] = {"oracle": pooled(o), "estimated": pooled(e),
                       "found_mean": mean(r["found"] for r in e)}
        results["embeddings"][emb] = {
            "threshold": best_thr,
            "dev_sweep": {str(k): v for k, v in sweep.items()},
            "test_oracle": pooled(rows_oracle),
            "test_estimated": pooled(rows_est),
            "by_speakers": {str(k): v for k, v in by_n.items()},
        }
        log(f"[{emb}] test DER oracle-k {pooled(rows_oracle)['der']:.3f}, estimated-k {pooled(rows_est)['der']:.3f} (thr {best_thr})")

    # pick the model on dev only (no peeking at test)
    best = min(embeddings, key=lambda e: results["embeddings"][e]["dev_sweep"][str(results["embeddings"][e]["threshold"])]["der"])
    thr = results["embeddings"][best]["threshold"]
    results["selected"] = {"embedding": best, "threshold": thr}
    d = diarizers[best]
    log(f"selected on dev: {best} @ {thr}")

    # 2a. overlap sweep (4 speakers)
    results["overlap_sweep"] = []
    for ovp in [0.0, 0.25, 0.5, 0.75]:
        cs = conversations(pool, test_spk, counts=[4], per_count=per, overlap=ovp, max_overlap=3.0, seed0=3)
        o = pooled([score(d, c, 4) for c in cs])
        e = pooled([score(d, c, 0, thr) for c in cs])
        share = mean(c.overlap_ratio for c in cs)
        results["overlap_sweep"].append({"overlap_prob": ovp, "overlap_share": share, "oracle": o, "estimated": e})
        log(f"overlap {share:.2f}: DER oracle {o['der']:.3f} (miss {o['miss']:.3f}) est {e['der']:.3f}")

    # 2b. noise sweep (4 speakers)
    results["noise_sweep"] = []
    for snr in [None, 20.0, 10.0, 5.0, 0.0]:
        cs = conversations(pool, test_spk, counts=[4], per_count=per, overlap=0.2, snr=snr, seed0=4)
        o = pooled([score(d, c, 4) for c in cs])
        e = pooled([score(d, c, 0, thr) for c in cs])
        results["noise_sweep"].append({"snr_db": snr, "oracle": o, "estimated": e})
        log(f"snr {snr}: DER oracle {o['der']:.3f} est {e['der']:.3f}")

    # 3. who said what (cpWER)
    if args.asr:
        results["attribution"] = attribution(args, pool, test_spk, d, thr, per)

    # 4. AMI
    if args.ami:
        thresholds = {e: results["embeddings"][e]["threshold"] for e in embeddings}
        chosen = diarizers if args.ami_all_embeddings else {best: diarizers[best]}
        results["ami"] = ami(args, chosen, thresholds, best, cache)

    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=_clean), encoding="utf-8")
    static = ROOT / "src" / "asrserve" / "web" / "static" / "diarization.json"
    static.write_text(json.dumps(results, default=_clean), encoding="utf-8")
    write_markdown(results)
    chart(results)
    log("done")


def _clean(o):
    if isinstance(o, float | np.floating):
        return round(float(o), 4)
    return str(o)


def attribution(args, pool, test_spk, d: Diarizer, thr: float, per: int) -> dict:
    import soundfile as sf

    from asrserve.inference.model import WhisperASR

    log(f"cpWER: loading Whisper {args.asr}")
    asr = WhisperASR(args.asr, "cpu", "int8", vad_filter=False, beam_size=5)
    out = {"model": args.asr, "rows": []}
    for ovp in [0.0, 0.3]:
        cs = conversations(pool, test_spk, counts=[3], per_count=per, overlap=ovp, seed0=5)
        acc = {k: [0.0, 0.0] for k in ["oracle_segment", "oracle_word", "system_segment", "system_word", "plain"]}
        for c in cs:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, c.audio, SR)
                path = tmp.name
            try:
                res = asr.transcribe(path, word_timestamps=True, vad_filter=False)
            finally:
                Path(path).unlink(missing_ok=True)
            ref = c.speaker_texts()
            e, n = edit_counts(" ".join(c.texts), " ".join(s.text for s in res.segments))
            acc["plain"][0] += e
            acc["plain"][1] += n
            system = d.diarize(c.audio, 0, thr).turns
            for name, turns in [("oracle", c.turns), ("system", system)]:
                # segment level: one label per Whisper segment
                labels = assign_speakers(res.segments, turns)
                hyp: dict[str, list[str]] = {}
                for seg, lab in zip(res.segments, labels, strict=True):
                    hyp.setdefault(lab or "?", []).append(seg.text)
                m = cpwer(ref, {k: " ".join(v) for k, v in hyp.items()})
                acc[f"{name}_segment"][0] += m["errors"]
                acc[f"{name}_segment"][1] += m["ref_words"]
                # word level
                words = [w for s in res.segments for w in (s.words or [])]
                hyp = {}
                for spk, _a, _b, text in split_by_speaker(words, turns):
                    hyp.setdefault(spk or "?", []).append(text)
                m = cpwer(ref, {k: " ".join(v) for k, v in hyp.items()})
                acc[f"{name}_word"][0] += m["errors"]
                acc[f"{name}_word"][1] += m["ref_words"]
        row = {"overlap_prob": ovp, "overlap_share": mean(c.overlap_ratio for c in cs), "conversations": len(cs)}
        row.update({k: v[0] / v[1] for k, v in acc.items()})
        out["rows"].append(row)
        log(f"cpWER overlap {ovp}: " + ", ".join(f"{k} {row[k]:.3f}" for k in acc))
    return out


def ami(args, diarizers, thresholds: dict[str, float], best: str, cache) -> dict:
    meetings = AMI_TEST[: args.ami]
    out = {"meetings": meetings, "rows": [], "by_embedding": {}}
    loaded = []
    for m in meetings:
        log(f"AMI {m}: loading")
        loaded.append(ami_meeting(cache, m))
    out["hours"] = sum(x.audio.size for x in loaded) / SR / 3600
    for emb, d in diarizers.items():
        rows: dict[str, list] = {"oracle": [], "estimated": [], "oracle_collar": []}
        for mt in loaded:
            res_o = d.diarize(mt.audio, mt.num_speakers)
            res_e = d.diarize(mt.audio, 0, thresholds[emb])
            for key, res, collar in [("oracle", res_o, 0.0), ("estimated", res_e, 0.0), ("oracle_collar", res_o, 0.25)]:
                m = der(mt.turns, res.turns, collar=collar, uem=mt.uem)
                rows[key].append({**m, "found": res.num_speakers, "true": mt.num_speakers, "rtf": res.rtf, "meeting": mt.id})
            log(f"AMI {mt.id} [{emb}]: DER oracle {rows['oracle'][-1]['der']:.3f}, est {rows['estimated'][-1]['der']:.3f} "
                f"(found {res_e.num_speakers}/{mt.num_speakers})")
        out["by_embedding"][emb] = {k: pooled(v) for k, v in rows.items()}
        if emb == best:
            out["rows"] = rows["oracle"]
    return out


def write_markdown(r: dict) -> None:
    m = r["meta"]
    L = ["# Speaker diarization benchmark", "",
         f"CPU: {m['cpu']}, {m['threads']} threads, Python {m['python']}, {m['date']}.", "",
         "Pipeline: pyannote segmentation-3.0 -> speaker embedding -> clustering (sherpa-onnx, ONNX on CPU).",
         ("DER = missed speech + false alarm + speaker confusion, as a share of reference speech; "
         "overlapping speech is scored, no forgiveness collar unless stated."), "",
         "## Synthetic conversations (LibriSpeech test-clean)", "",
         (f"{m['test_conversations']} test conversations ({m['test_minutes']} min, 2-6 speakers, "
         f"{m['test_overlap_share']:.0%} of speech overlapped) from {m['speakers']['test']} speakers never used for tuning; "
         f"the clustering threshold and the model were chosen on {m['dev_conversations']} conversations from the other "
         f"{m['speakers']['dev']} speakers."), "",
         "| Embedding model | Threshold (dev) | DER, k given | DER, k estimated | Speaker count right | RTF |",
         "|---|---|---|---|---|---|"]
    for emb, e in r["embeddings"].items():
        o, s = e["test_oracle"], e["test_estimated"]
        star = " (selected)" if emb == r["selected"]["embedding"] else ""
        L.append(f"| {emb}{star} | {e['threshold']} | {o['der']:.1%} | {s['der']:.1%} | {s['speaker_count_correct']:.0%} | {o['rtf']:.3f} |")
    sel = r["embeddings"][r["selected"]["embedding"]]
    L += ["", f"By number of speakers ({r['selected']['embedding']}):", "",
          "| Speakers | DER, k given | DER, k estimated | Speakers found (mean) | Miss | False alarm | Confusion (k est.) |",
          "|---|---|---|---|---|---|---|"]
    for n, v in sel["by_speakers"].items():
        L.append(f"| {n} | {v['oracle']['der']:.1%} | {v['estimated']['der']:.1%} | {v['found_mean']:.1f} | "
                 f"{v['estimated']['miss']:.1%} | {v['estimated']['false_alarm']:.1%} | {v['estimated']['confusion']:.1%} |")
    L += ["", "### Overlapping speech (4 speakers, k given)", "", "| Overlapped share of speech | DER | Miss | False alarm | Confusion |", "|---|---|---|---|---|"]
    for v in r["overlap_sweep"]:
        o = v["oracle"]
        L.append(f"| {v['overlap_share']:.0%} | {o['der']:.1%} | {o['miss']:.1%} | {o['false_alarm']:.1%} | {o['confusion']:.1%} |")
    L += ["", "### Background noise (4 speakers)", "", "| SNR | DER, k given | DER, k estimated |", "|---|---|---|"]
    for v in r["noise_sweep"]:
        L.append(f"| {'clean' if v['snr_db'] is None else str(int(v['snr_db'])) + ' dB'} | {v['oracle']['der']:.1%} | {v['estimated']['der']:.1%} |")
    if "attribution" in r:
        a = r["attribution"]
        L += ["", f"## Who said what: cpWER with Whisper {a['model']} (3 speakers)", "",
              "| Overlap share | Plain WER (no speakers) | Oracle turns, per segment | Oracle turns, per word | System, per segment | System, per word |",
              "|---|---|---|---|---|---|"]
        for v in a["rows"]:
            L.append(f"| {v['overlap_share']:.0%} | {v['plain']:.1%} | {v['oracle_segment']:.1%} | {v['oracle_word']:.1%} | "
                     f"{v['system_segment']:.1%} | {v['system_word']:.1%} |")
    if "ami" in r:
        a = r["ami"]
        L += ["", f"## AMI meetings ({len(a['meetings'])} test meetings, {a['hours']:.1f} h, Mix-Headset)", "",
              ("Reference: pyannote/AMI-diarization-setup `only_words`, scored inside the UEM, no collar, overlap "
               "scored (the \"Full\" setup). For scale: pyannote's own speaker-diarization-3.1 pipeline reports 18.8% DER "
               "on the full 16-meeting test set in this setup (k estimated)."), "",
              "| Embedding | DER, k given | DER, k given, collar 0.25 s | DER, k estimated | Miss | False alarm | Confusion |",
              "|---|---|---|---|---|---|---|"]
        for emb, v in a["by_embedding"].items():
            L.append(f"| {emb} | {v['oracle']['der']:.1%} | {v['oracle_collar']['der']:.1%} | {v['estimated']['der']:.1%} | "
                     f"{v['oracle']['miss']:.1%} | {v['oracle']['false_alarm']:.1%} | {v['oracle']['confusion']:.1%} |")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def chart(r: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2563eb", "#d97706", "#7c3aed", "#059669"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    for (emb, e), col in zip(r["embeddings"].items(), colors, strict=False):
        ns = list(e["by_speakers"])
        ax.plot([int(n) for n in ns], [e["by_speakers"][n]["estimated"]["der"] * 100 for n in ns], marker="o", lw=2, color=col, label=emb)
    ax.set_xticks([int(n) for n in next(iter(r["embeddings"].values()))["by_speakers"]])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Speakers in the conversation")
    ax.set_ylabel("DER, %  (speaker count estimated)")
    ax.set_title("Synthetic conversations, unseen speakers", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    sw = r["overlap_sweep"]
    x = [v["overlap_share"] * 100 for v in sw]
    bottom = np.zeros(len(sw))
    for key, col, lab in [("miss", "#94a3b8", "Missed speech"), ("false_alarm", "#d97706", "False alarm"), ("confusion", "#2563eb", "Speaker confusion")]:
        vals = np.array([v["oracle"][key] * 100 for v in sw])
        ax.bar([f"{xx:.0f}%" for xx in x], vals, bottom=bottom, color=col, label=lab, width=0.6, edgecolor="white", linewidth=2)
        bottom += vals
    ax.set_xlabel("Share of speech that overlaps")
    ax.set_ylabel("DER, %  (4 speakers, k given)")
    ax.set_title(f"Where the errors come from ({r['selected']['embedding']})", fontsize=10)
    ax.set_ylim(0, max(bottom) * 1.3 if len(bottom) else 1)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e2e8f0", lw=0.8)
        a.set_axisbelow(True)
    fig.tight_layout()
    path = ROOT / "docs" / "images" / "diarization_der.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()

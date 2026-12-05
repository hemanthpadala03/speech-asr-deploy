"""Full benchmark and evaluation suite: one command, every number the project claims.

    python scripts/benchmark_suite.py --audio path/to/meeting.mp3            # everything except the local LLM
    python scripts/benchmark_suite.py --audio talk.mp3 --llm                  # + Q4/Q8/F16 local-LLM study (~5 GB download)
    python scripts/benchmark_suite.py --audio talk.mp3 --only asr_decoding    # one section
    python scripts/benchmark_suite.py --quick --audio talk.mp3                # small run to check the setup

Sections:
  asr_accuracy   Whisper tiny/base/small x int8/float32 (and float16/int8_float16 on a GPU):
                 word error rate on LibriSpeech (73 human-transcribed clips), speed, memory.
  asr_decoding   Your meeting recording: baseline vs voice activity detection vs batched decoding.
  retrieval      Keyword (BM25) vs hybrid (BM25 + embeddings, RRF): recall@k and MRR.
  agent          The tool-calling agent vs a classic one-shot RAG baseline, same LLM and scoring,
                 on single-meeting and cross-meeting questions. Needs an LLM key (.env).
  llm_quant      Optional (--llm): a local LLM in 4-bit, 8-bit and 16-bit (llama.cpp GGUF):
                 accuracy on the gold questions, tokens/s, memory, file size.

Every Whisper and LLM configuration runs in a fresh subprocess, so memory numbers are clean.
Results are saved after each section to benchmarks/results.json (and copied for the web
app's Benchmarks page), with a readable benchmarks/RESULTS.md that ends with CV-ready lines.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "benchmarks"
WEB_COPY = ROOT / "src" / "asrserve" / "web" / "static" / "benchmarks.json"
CHART_DIR = ROOT / "docs" / "images"
CACHE = ROOT / "data" / "bench_cache"
SECTIONS = ("asr_accuracy", "asr_decoding", "retrieval", "agent", "llm_quant")

DECODING = [
    # label, vad, batch_size, beam_size
    ("Baseline: sequential, no VAD, beam 5", False, 0, 5),
    ("+ Voice activity detection", True, 0, 5),
    ("+ Batched x8", True, 8, 5),
    ("+ Batched x8, beam 1", True, 8, 1),
]
LLM_QUANTS = [("Q4_K_M", "q4_k_m"), ("Q8_0", "q8_0"), ("F16", "fp16")]
OLLAMA_TAGS = {"Q4_K_M": "q4_K_M", "Q8_0": "q8_0", "F16": "fp16"}


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def run_worker(module: str, cfg: dict[str, Any], timeout: int = 3600) -> dict[str, Any]:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    try:
        proc = subprocess.run(
            [sys.executable, "-m", module], input=json.dumps(cfg), capture_output=True,
            text=True, encoding="utf-8", timeout=timeout, env=env, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timed out after {timeout} s", "config": cfg.get("label")}
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("@@RESULT@@")), None)
    if not line:
        return {"ok": False, "error": (proc.stderr or proc.stdout or "no output")[-1200:]}
    return json.loads(line[len("@@RESULT@@"):])


def pct_change(new: float | None, old: float | None) -> float | None:
    if new is None or old in (None, 0):
        return None
    return round((new - old) / old * 100, 1)


# ------------------------------------------------------------------ sections


def section_asr_accuracy(args: argparse.Namespace, info: dict) -> dict:
    from asrserve.bench.datasets import load_librispeech_dummy

    clips = load_librispeech_dummy(CACHE / "librispeech_dummy", limit=args.clips)
    log(f"ASR accuracy: {len(clips)} LibriSpeech clips")
    targets = [("cpu", "int8"), ("cpu", "float32")]
    if info.get("cuda_devices") and not args.no_gpu:
        targets += [("cuda", "float16"), ("cuda", "int8_float16")]
    rows = []
    for model in args.models:
        for device, compute in targets:
            log(f"  whisper {model} {compute} on {device}")
            res = run_worker("asrserve.bench.asr_worker", {
                "label": f"{model} {compute} {device}", "model": model, "device": device, "compute_type": compute,
                "vad": False, "batch_size": 0, "beam_size": 5, "repeats": 1,
                "files": [c["path"] for c in clips], "references": [c["text"] for c in clips],
            })
            res.pop("texts", None)
            res.update({"model": model, "device": device, "compute_type": compute})
            if res.get("ok"):
                log(f"    WER {res.get('wer', 0):.1%}, RTF {res['rtf']}, memory {res.get('model_memory_mb')} MB")
            else:
                log(f"    failed: {res.get('error', '')[:200]}")
            rows.append(res)
    return {"dataset": "LibriSpeech (hf-internal-testing/librispeech_asr_dummy)", "clips": len(clips), "rows": rows}


def section_asr_decoding(args: argparse.Namespace, info: dict) -> dict:
    from asrserve.bench.metrics import wer

    if not args.audio:
        raise RuntimeError("--audio is required for this section")
    audio = str(Path(args.audio).expanduser())
    reference = Path(args.reference).read_text(encoding="utf-8") if args.reference else None
    configs = [(label, "cpu", "int8", vad, batch, beam) for label, vad, batch, beam in DECODING]
    if info.get("cuda_devices") and not args.no_gpu:
        configs.append(("GPU float16, batched x8", "cuda", "float16", True, 8, 5))
    rows, base, base_text = [], None, ""
    for label, device, compute, vad, batch, beam in configs:
        log(f"  {label} (whisper {args.decode_model})")
        res = run_worker("asrserve.bench.asr_worker", {
            "label": label, "model": args.decode_model, "device": device, "compute_type": compute,
            "vad": vad, "batch_size": batch, "beam_size": beam, "repeats": args.repeats, "files": [audio],
            **({"references": [reference]} if reference else {}),
        })
        res["label"] = label
        if res.get("ok"):
            text = res["texts"][0]
            if base is None:
                base, base_text = res, text
            res["time_change_pct"] = pct_change(res["asr_s"], base["asr_s"])
            res["agreement_with_baseline"] = round(max(0.0, 1 - wer(base_text, text)), 4)
            res["silence_removed_s"] = round(res["audio_s"] - res["speech_after_vad_s"], 1)
            log(f"    {res['asr_s']} s (RTF {res['rtf']}), {res['time_change_pct']}% vs baseline, "
                f"agreement {res['agreement_with_baseline']:.1%}")
        else:
            log(f"    failed: {res.get('error', '')[:200]}")
        res.pop("texts", None)
        rows.append(res)
    return {"audio": Path(audio).name, "model": args.decode_model, "rows": rows}


def section_retrieval(args: argparse.Namespace, info: dict) -> dict:
    from asrserve.bench.retrieval_eval import evaluate, load_questions
    from asrserve.meetings.retrieval import FastEmbedder, MeetingIndex
    from asrserve.meetings.store import load_sample_meeting

    ks = [1, 2, 4]
    questions = load_questions()
    meeting = load_sample_meeting()
    out: dict[str, Any] = {"questions": len(questions), "ks": ks}
    r = evaluate(MeetingIndex(meeting, embedder=None), questions, ks)
    out["keyword"] = {"recall": r["recall"], "mrr": round(r["mrr"], 3)}
    try:
        t0 = time.perf_counter()
        index = MeetingIndex(meeting, embedder=FastEmbedder(args.embedding_model))
        out["index_build_s"] = round(time.perf_counter() - t0, 2)
        r = evaluate(index, questions, ks)
        out["hybrid"] = {"recall": r["recall"], "mrr": round(r["mrr"], 3), "embedding_model": args.embedding_model}
    except Exception as exc:  # noqa: BLE001
        out["hybrid_error"] = f"{type(exc).__name__}: {exc}"
    log(f"  keyword MRR {out['keyword']['mrr']}, hybrid MRR {out.get('hybrid', {}).get('mrr')}")
    return out


def section_agent(args: argparse.Namespace, info: dict) -> dict:
    from asrserve.agents.assistant import Assistant
    from asrserve.agents.meeting_agent import build_tool_chat_client
    from asrserve.bench.agent_eval import evaluate
    from asrserve.config import get_settings

    client = build_tool_chat_client()
    if hasattr(client, "fallback_model"):
        client.fallback_model = None  # a fair comparison uses one model throughout
    copilot = Assistant.load("case_team_copilot")
    res = evaluate(client, copilot, limit=args.agent_limit, pause=args.pause, log=log,
                   max_steps=get_settings().agent_max_steps)
    return {"model": client.model, **res}


def _download(repo: str, filename: str, attempts: int = 3) -> str:
    from huggingface_hub import hf_hub_download

    for i in range(attempts):
        try:
            return hf_hub_download(repo, filename)
        except Exception as exc:  # flaky CDN connections: retry, then give up
            if i == attempts - 1:
                raise
            log(f"  download failed ({type(exc).__name__}), retrying")
            time.sleep(5 * (i + 1))
    raise AssertionError("unreachable")


def _ollama_pull(base: str, tag: str) -> None:
    import urllib.request

    req = urllib.request.Request(base + "/api/pull", data=json.dumps({"model": tag, "stream": False}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=3600) as resp:
        status = json.loads(resp.read().decode()).get("status")
    if status != "success":
        raise RuntimeError(f"ollama pull {tag}: {status}")


def section_llm_quant_ollama(args: argparse.Namespace, info: dict) -> dict:
    from asrserve.bench.retrieval_eval import load_questions
    from asrserve.meetings.store import load_sample_meeting

    base = args.ollama_url.rstrip("/")
    transcript = load_sample_meeting().transcript_text()
    questions = load_questions()
    rows = []
    for label, _ in LLM_QUANTS:
        tag = f"{args.ollama_model}-{OLLAMA_TAGS[label]}"
        log(f"  pulling {label}: {tag}")
        for i in range(3):
            try:
                _ollama_pull(base, tag)
                break
            except Exception as exc:  # noqa: BLE001 (flaky connections: retry, then record the failure)
                if i == 2:
                    rows.append({"ok": False, "quant": label, "error": f"{type(exc).__name__}: {exc}"})
                    tag = None
                    break
                log(f"  pull failed ({type(exc).__name__}), retrying")
                time.sleep(10 * (i + 1))
        if tag is None:
            continue
        log(f"  running {label}")
        res = run_worker("asrserve.bench.llm_worker", {
            "backend": "ollama", "ollama_url": base, "quant": label, "model_tag": tag,
            "questions": questions, "transcript": transcript,
        })
        if res.get("ok"):
            log(f"    accuracy {res['accuracy']:.0%}, {res['tokens_per_s']} tok/s, {res['peak_memory_mb']} MB, {res['file_gb']} GB")
        else:
            log(f"    failed: {res.get('error', '')[:200]}")
        rows.append(res)
    return {"model": f"Qwen2.5-1.5B-Instruct ({args.ollama_model})", "backend": "ollama (CPU)",
            "task": "12 gold questions, transcript in prompt", "rows": rows}


def section_llm_quant(args: argparse.Namespace, info: dict) -> dict:
    if args.llm_backend == "ollama":
        return section_llm_quant_ollama(args, info)
    # The Xet transfer client drops connections on some networks; plain HTTP downloads are more reliable.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import list_repo_files

    from asrserve.bench.retrieval_eval import load_questions
    from asrserve.meetings.store import load_sample_meeting

    try:
        import llama_cpp  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("llama-cpp-python isn't installed (see docs/BENCHMARKS.md)") from exc
    files = list_repo_files(args.llm_repo)
    transcript = load_sample_meeting().transcript_text()
    questions = load_questions()
    rows = []
    for label, pattern in LLM_QUANTS:
        parts = sorted(f for f in files if f.lower().endswith(".gguf") and pattern in f.lower())
        if not parts:
            rows.append({"ok": False, "quant": label, "error": f"no {pattern} file in {args.llm_repo}"})
            continue
        log(f"  downloading {label}: {', '.join(parts)}")
        paths = [_download(args.llm_repo, p) for p in parts]
        log(f"  running {label}")
        res = run_worker("asrserve.bench.llm_worker", {
            "quant": label, "model_name": args.llm_repo, "model_path": paths[0],
            "questions": questions, "transcript": transcript,
        })
        if res.get("ok"):
            res["file_gb"] = round(sum(Path(p).stat().st_size for p in paths) / 1e9, 2)
            log(f"    accuracy {res['accuracy']:.0%}, {res['tokens_per_s']} tok/s, {res['peak_memory_mb']} MB, {res['file_gb']} GB")
        else:
            log(f"    failed: {res.get('error', '')[:200]}")
        rows.append(res)
    return {"model": args.llm_repo, "task": "12 gold questions, transcript in prompt", "rows": rows}


# ------------------------------------------------------------------ headlines


def headlines(results: dict) -> list[dict]:
    """The before -> after numbers worth quoting, each with how it was achieved."""
    out: list[dict] = []
    acc = {(r["model"], r["device"], r["compute_type"]): r for r in results.get("asr_accuracy", {}).get("rows", []) if r.get("ok")}
    for model in ("base", "small", "tiny"):
        q8, f32 = acc.get((model, "cpu", "int8")), acc.get((model, "cpu", "float32"))
        if q8 and f32:
            out.append({
                "area": "Quantization (Whisper)",
                "claim": f"int8 instead of float32 for Whisper {model} on CPU",
                "speed_change_pct": pct_change(q8["asr_s"], f32["asr_s"]),
                "memory_change_pct": pct_change(q8.get("model_memory_mb"), f32.get("model_memory_mb")),
                "wer_before": f32.get("wer"), "wer_after": q8.get("wer"),
                "how": "CTranslate2 int8 weights (faster-whisper compute_type=int8)",
            })
            break
    sizes = {m: acc.get((m, "cpu", "int8")) for m in ("tiny", "base", "small")}
    if sizes.get("base") and sizes.get("small"):
        b, s = sizes["base"], sizes["small"]
        out.append({
            "area": "Model choice",
            "claim": "Whisper small vs base (int8, CPU)",
            "wer_before": b.get("wer"), "wer_after": s.get("wer"),
            "wer_change_pct": pct_change(s.get("wer"), b.get("wer")),
            "speed_change_pct": pct_change(s["asr_s"], b["asr_s"]),
            "how": "larger model: fewer word errors, more processing time",
        })
    gpu = acc.get(("base", "cuda", "float16"))
    if gpu and acc.get(("base", "cpu", "int8")):
        out.append({
            "area": "GPU",
            "claim": "Whisper base on GPU (float16) vs CPU (int8)",
            "speed_change_pct": pct_change(gpu["asr_s"], acc[("base", "cpu", "int8")]["asr_s"]),
            "how": "CUDA via CTranslate2",
        })
    dec = [r for r in results.get("asr_decoding", {}).get("rows", []) if r.get("ok")]
    if len(dec) > 1:
        cpu_rows = [r for r in dec[1:] if r["config"].get("device", "cpu") == "cpu"]
        best = min(cpu_rows or dec[1:], key=lambda r: r["asr_s"])
        out.append({
            "area": "Decoding pipeline",
            "claim": f"{best['label'].lstrip('+ ')} vs sequential decoding on a real meeting recording",
            "speed_change_pct": best["time_change_pct"],
            "agreement_with_baseline": best["agreement_with_baseline"],
            "rtf_before": dec[0]["rtf"], "rtf_after": best["rtf"],
            "how": "Silero VAD drops silence; BatchedInferencePipeline decodes speech chunks in parallel",
        })
    ret = results.get("retrieval", {})
    if ret.get("hybrid"):
        k, h = ret["keyword"], ret["hybrid"]
        out.append({
            "area": "Retrieval",
            "claim": "hybrid search (BM25 + bge-small embeddings, RRF) vs keyword only",
            "recall1_before": k["recall"].get("1", k["recall"].get(1)), "recall1_after": h["recall"].get("1", h["recall"].get(1)),
            "mrr_before": k["mrr"], "mrr_after": h["mrr"],
            "how": "reciprocal rank fusion of two rankings",
        })
    ag = results.get("agent", {})
    if ag.get("agent") and ag.get("rag"):
        a, r = ag["agent"]["summary"], ag["rag"]["summary"]
        out.append({
            "area": "Agent",
            "claim": "tool-calling agent vs one-shot RAG (same LLM, same index, same scoring)",
            "correct_before": r["all"]["correct"], "correct_after": a["all"]["correct"],
            "cross_correct_before": r["cross_meeting"]["correct"], "cross_correct_after": a["cross_meeting"]["correct"],
            "cited_gold_before": r["all"]["cited_gold"], "cited_gold_after": a["all"]["cited_gold"],
            "latency_before": r["all"]["median_latency_s"], "latency_after": a["all"]["median_latency_s"],
            "tokens_before": r["all"]["mean_tokens"], "tokens_after": a["all"]["mean_tokens"],
            "how": "the model plans lookups: per-meeting/all-meeting search, time-range reads, structured action items",
        })
    lq = {r["quant"]: r for r in results.get("llm_quant", {}).get("rows", []) if r.get("ok")}
    if lq.get("Q4_K_M") and lq.get("F16"):
        q4, f16 = lq["Q4_K_M"], lq["F16"]
        out.append({
            "area": "Quantization (LLM)",
            "claim": f"4-bit (Q4_K_M) vs 16-bit {results['llm_quant']['model'].split('/')[-1]}",
            "size_change_pct": pct_change(q4["file_gb"], f16["file_gb"]),
            "memory_change_pct": pct_change(q4.get("peak_memory_mb"), f16.get("peak_memory_mb")),
            "tokens_per_s_change_pct": pct_change(q4["tokens_per_s"], f16["tokens_per_s"]),
            "accuracy_before": f16["accuracy"], "accuracy_after": q4["accuracy"],
            "how": "llama.cpp k-quant GGUF" + (" via Ollama" if results["llm_quant"].get("backend", "").startswith("ollama") else ""),
        })
    return out


def cv_lines(heads: list[dict]) -> list[str]:
    """Phrase only real improvements; anything that got worse or didn't change is left out."""
    lines = []
    for h in heads:
        a = h["area"]
        speed = h.get("speed_change_pct")
        if a == "Quantization (Whisper)" and speed is not None and speed < 0:
            mem = h.get("memory_change_pct")
            mem_txt = f" and {abs(mem):.0f}% less memory" if mem is not None and mem < -1 else ""
            lines.append(f"Quantized Whisper to int8 (CTranslate2): {abs(speed):.0f}% faster CPU transcription{mem_txt}, "
                         f"word error rate {fmt_pct(h.get('wer_before'))} → {fmt_pct(h.get('wer_after'))} on LibriSpeech.")
        elif a == "Decoding pipeline" and speed is not None and speed < 0:
            how = "batched decoding (8 speech chunks in parallel)" + (" with greedy search" if "beam 1" in h["claim"] else "")
            lines.append(f"Cut transcription time of a 4-minute meeting by {abs(speed):.0f}% (real-time factor {h['rtf_before']} → "
                         f"{h['rtf_after']}) with {how}, at {h['agreement_with_baseline']:.0%} word agreement with sequential decoding.")
        elif a == "Model choice" and h.get("wer_change_pct") is not None and h["wer_change_pct"] < 0:
            lines.append(f"Benchmarked Whisper sizes: small cuts word error rate {abs(h['wer_change_pct']):.0f}% vs base "
                         f"({fmt_pct(h['wer_before'])} → {fmt_pct(h['wer_after'])}) at {speed:+.0f}% processing time.")
        elif a == "Retrieval" and h["mrr_after"] > h["mrr_before"]:
            lines.append(f"Hybrid retrieval (BM25 + embeddings, RRF) raised MRR from {h['mrr_before']:.2f} to {h['mrr_after']:.2f} "
                         f"(recall@1 {fmt_pct(h['recall1_before'])} → {fmt_pct(h['recall1_after'])}).")
        elif a == "Agent" and h.get("correct_after") is not None:
            ratio = (h["tokens_after"] / h["tokens_before"]) if h.get("tokens_before") else None
            lines.append(f"Built an eval harness (gold questions, citation checks) comparing a tool-calling agent with one-shot RAG: "
                         f"agent {fmt_pct(h['correct_after'])} correct, RAG {fmt_pct(h['correct_before'])}, "
                         f"{fmt_pct(h['cited_gold_after'])} of agent answers citing the exact source line"
                         + (f", at {ratio:.1f}x the tokens of RAG." if ratio else "."))
        elif a == "Quantization (LLM)" and h.get("size_change_pct") is not None:
            lines.append(f"4-bit quantization of a local LLM: {abs(h['size_change_pct']):.0f}% smaller file, "
                         f"{h['tokens_per_s_change_pct']:+.0f}% tokens/s, accuracy {fmt_pct(h['accuracy_before'])} → {fmt_pct(h['accuracy_after'])}.")
        elif a == "GPU" and speed is not None and speed < 0:
            lines.append(f"GPU (float16) transcription {abs(speed):.0f}% faster than int8 on CPU.")
    return lines


def fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1%}" if v < 0.1 else f"{v:.0%}"


# ------------------------------------------------------------------ report + charts


def write_report(results: dict) -> Path:
    info = results["machine"]
    L = [f"# Benchmark results ({results['finished_at'][:10]})", "",
         (f"Machine: {info.get('cpu')}, {info.get('cores')} cores, {info.get('ram_gb', '?')} GB RAM, {info.get('os')}, "
         f"CUDA devices: {info.get('cuda_devices', 0)}. faster-whisper {info.get('faster_whisper_version')}, "
         f"CTranslate2 {info.get('ctranslate2_version')}."), ""]
    heads = results.get("headlines", [])
    if heads:
        L += ["## CV-ready lines", ""] + [f"- {line}" for line in results.get("cv_lines", [])] + [""]
    acc = results.get("asr_accuracy", {})
    if acc.get("rows"):
        L += [f"## Whisper accuracy, speed and memory ({acc['clips']} LibriSpeech clips)", "",
              "| Model | Device | Compute | WER | RTF | × real time | Load (s) | Memory (MB) |", "|---|---|---|---|---|---|---|---|"]
        for r in acc["rows"]:
            if r.get("ok"):
                L.append(f"| {r['model']} | {r['device']} | {r['compute_type']} | {r.get('wer', 0):.1%} | {r['rtf']} | "
                         f"{r['x_realtime']} | {r['load_s']} | {r.get('model_memory_mb')} |")
            else:
                L.append(f"| {r['model']} | {r['device']} | {r['compute_type']} | failed: {r.get('error', '')[:80]} | | | | |")
        L.append("")
    dec = results.get("asr_decoding", {})
    if dec.get("rows"):
        L += [f"## Decoding settings on `{dec['audio']}` (Whisper {dec['model']})", "",
              "| Setting | Audio (s) | Silence removed (s) | Processing (s) | RTF | Time vs baseline | Agreement |", "|---|---|---|---|---|---|---|"]
        for r in dec["rows"]:
            if r.get("ok"):
                L.append(f"| {r['label']} | {r['audio_s']} | {r['silence_removed_s']} | {r['asr_s']} | {r['rtf']} | "
                         f"{r['time_change_pct']:+.1f}% | {r['agreement_with_baseline']:.1%} |")
        L.append("")
    ret = results.get("retrieval", {})
    if ret.get("keyword"):
        L += [f"## Retrieval ({ret['questions']} gold questions)", "", "| Retriever | recall@1 | recall@2 | recall@4 | MRR |", "|---|---|---|---|---|"]
        for name in ("keyword", "hybrid"):
            if ret.get(name):
                rec = {str(k): v for k, v in ret[name]["recall"].items()}
                L.append(f"| {name} | {rec['1']:.0%} | {rec['2']:.0%} | {rec['4']:.0%} | {ret[name]['mrr']:.2f} |")
        L.append("")
    ag = results.get("agent", {})
    if ag.get("agent") or ag.get("rag"):
        L += [f"## Agent vs one-shot RAG ({ag.get('model')})", "",
              "| Mode | Questions | Correct | Cross-meeting correct | Cites gold line | Grounded | Median latency (s) | Model calls | Tokens |",
              "|---|---|---|---|---|---|---|---|---|"]
        for mode in ("rag", "agent"):
            if ag.get(mode):
                s, c = ag[mode]["summary"]["all"], ag[mode]["summary"]["cross_meeting"]
                L.append(f"| {mode} | {s['questions']} | {fmt_pct(s['correct'])} | {fmt_pct(c['correct'])} | {fmt_pct(s['cited_gold'])} | "
                         f"{fmt_pct(s['grounded'])} | {s['median_latency_s']} | {s['mean_llm_calls']} | {s['mean_tokens']} |")
        L.append("")
    lq = results.get("llm_quant", {})
    if lq.get("rows"):
        L += [f"## Local LLM quantization ({lq['model']})", "", "| Quant | File (GB) | Peak memory (MB) | Tokens/s | Accuracy | s/answer |", "|---|---|---|---|---|---|"]
        for r in lq["rows"]:
            if r.get("ok"):
                L.append(f"| {r['quant']} | {r['file_gb']} | {r['peak_memory_mb']} | {r['tokens_per_s']} | {fmt_pct(r['accuracy'])} | {r['seconds_per_answer']} |")
            else:
                L.append(f"| {r['quant']} | failed: {r.get('error', '')[:80]} | | | | |")
        L.append("")
    errs = results.get("errors", {})
    if errs:
        L += ["## Sections that didn't run", ""] + [f"- **{k}**: {v}" for k, v in errs.items()] + [""]
    path = OUT_DIR / "RESULTS.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


BEFORE, AFTER, THIRD = "#e8833a", "#0b8f6c", "#6a4ce2"  # baseline, improved, third series (validated pair/trio)
INK, MUTED, GRID = "#18201d", "#5d6863", "#e6e9e7"


def _style(plt) -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
        "font.size": 9.5, "legend.frameon": False, "legend.fontsize": 9,
    })


def _bar_labels(ax, bars, fmt) -> None:
    for bar in bars:
        ax.annotate(fmt(bar.get_height()), (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=INK)


def write_charts(results: dict) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return []
    _style(plt)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []

    def save_fig(fig, name: str) -> None:
        made.append(CHART_DIR / name)
        fig.tight_layout()
        fig.savefig(made[-1], dpi=160)
        plt.close(fig)

    rows = [r for r in results.get("asr_accuracy", {}).get("rows", []) if r.get("ok")]
    if rows:
        # 1. speed vs accuracy: every configuration, labelled directly
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        groups = [("CPU int8", lambda r: r["device"] == "cpu" and r["compute_type"] == "int8", AFTER, "o"),
                  ("CPU float32", lambda r: r["device"] == "cpu" and r["compute_type"] == "float32", BEFORE, "s"),
                  ("GPU (float16 / int8_float16)", lambda r: r["device"] == "cuda", THIRD, "^")]
        for label, keep, color, marker in groups:
            g = [r for r in rows if keep(r)]
            if not g:
                continue
            ax.scatter([r["rtf"] for r in g], [r["wer"] * 100 for r in g], s=70, color=color, marker=marker,
                       edgecolor="white", linewidth=1.5, label=label, zorder=3)
            for r in g:
                tag = r["model"] + ("" if r["device"] == "cpu" else f" {r['compute_type'].replace('int8_float16', 'i8f16').replace('float16', 'f16')}")
                ax.annotate(tag, (r["rtf"], r["wer"] * 100), xytext=(6, 3), textcoords="offset points", fontsize=8, color=INK)
        ax.set_xscale("log")
        ax.set_xlabel("Real-time factor, log scale (lower = faster)")
        ax.set_ylabel("Word error rate (%)")
        ax.set_title("Whisper: speed vs accuracy (73 LibriSpeech clips)")
        ax.legend(loc="upper right")
        save_fig(fig, "bench_speed_vs_accuracy.png")

        # 2. int8 vs float32 on CPU: time and memory as two panels (never two y-axes)
        cpu = {(r["model"], r["compute_type"]): r for r in rows if r["device"] == "cpu"}
        models = [m for m in ("tiny", "base", "small") if (m, "int8") in cpu and (m, "float32") in cpu]
        if models:
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
            x = np.arange(len(models))
            w = 0.38
            for ax, key, title, unit in ((axes[0], "rtf", "Processing time (real-time factor)", ""), (axes[1], "model_memory_mb", "Memory (MB)", " MB")):
                f32 = [cpu[(m, "float32")].get(key) or 0 for m in models]
                q8 = [cpu[(m, "int8")].get(key) or 0 for m in models]
                b1 = ax.bar(x - w / 2, f32, w, color=BEFORE, label="float32", edgecolor="white", linewidth=1.5)
                b2 = ax.bar(x + w / 2, q8, w, color=AFTER, label="int8", edgecolor="white", linewidth=1.5)
                fmt = (lambda v: f"{v:.2f}") if key == "rtf" else (lambda v: f"{v:,.0f}")
                _bar_labels(ax, b1, fmt)
                for bar, a, b in zip(b2, q8, f32, strict=True):
                    ax.annotate(f"{fmt(a)}\n{100 * (a - b) / b:+.0f}%" if b else fmt(a), (bar.get_x() + bar.get_width() / 2, a),
                                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=INK)
                ax.set_xticks(x, [f"Whisper {m}" for m in models])
                ax.set_title(title)
                ax.set_ylim(0, max(f32 + q8) * 1.3)
                ax.grid(axis="x", visible=False)
            axes[0].legend(loc="upper left")
            fig.suptitle("int8 vs float32 on CPU: same model, same clips", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
            save_fig(fig, "bench_quantization.png")

    dec = [r for r in results.get("asr_decoding", {}).get("rows", []) if r.get("ok")]
    if dec:
        # 3. decoding pipeline on the real meeting
        fig, ax = plt.subplots(figsize=(8, 3.6))
        labels = [r["label"].replace("Baseline: ", "Baseline\n") for r in dec][::-1]
        vals = [r["asr_s"] for r in dec][::-1]
        colors = [BEFORE if i == 0 else AFTER for i in range(len(dec))][::-1]
        bars = ax.barh(labels, vals, color=colors, edgecolor="white", linewidth=1.5, height=0.62)
        for bar, r in zip(bars, dec[::-1], strict=True):
            change = "" if not r.get("time_change_pct") else f"  ({r['time_change_pct']:+.0f}%)"
            ax.annotate(f"{r['asr_s']:.1f} s{change}", (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(0, max(vals) * 1.3)
        ax.set_xlabel(f"Processing time (s) for {dec[0]['audio_s']:.0f} s of audio")
        ax.set_title("Decoding settings on a real 4-minute meeting (Whisper base)")
        ax.grid(axis="y", visible=False)
        save_fig(fig, "bench_decoding.png")

    ret = results.get("retrieval", {})
    if ret.get("keyword") and ret.get("hybrid"):
        # 4. retrieval
        ks = ["1", "2", "4"]
        rec = lambda r: [100 * float(r["recall"].get(k, r["recall"].get(int(k), 0)) or 0) for k in ks]
        fig, ax = plt.subplots(figsize=(7.5, 4))
        x = np.arange(len(ks))
        w = 0.38
        b1 = ax.bar(x - w / 2, rec(ret["keyword"]), w, color=BEFORE, edgecolor="white", linewidth=1.5, label=f"Keyword BM25 (MRR {ret['keyword']['mrr']:.2f})")
        b2 = ax.bar(x + w / 2, rec(ret["hybrid"]), w, color=AFTER, edgecolor="white", linewidth=1.5, label=f"Hybrid BM25 + embeddings (MRR {ret['hybrid']['mrr']:.2f})")
        _bar_labels(ax, b1, lambda v: f"{v:.0f}%")
        _bar_labels(ax, b2, lambda v: f"{v:.0f}%")
        ax.set_xticks(x, [f"recall@{k}" for k in ks])
        ax.set_ylim(0, 125)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Gold answer in top k (%)")
        ax.set_title("Retrieval: keyword vs hybrid (12 gold questions)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2)
        ax.grid(axis="x", visible=False)
        save_fig(fig, "bench_retrieval.png")

    ag = results.get("agent", {})
    if ag.get("agent") and ag.get("rag"):
        # 5. agent vs RAG: quality panel + cost panel
        sa, sr = ag["agent"]["summary"], ag["rag"]["summary"]
        metrics = [("Correct", lambda s: s["all"]["correct"]), ("Cross-meeting\ncorrect", lambda s: s["cross_meeting"]["correct"]),
                   ("Cites the\ngold line", lambda s: s["all"]["cited_gold"]), ("Citations\nvalid", lambda s: s["all"]["grounded"])]
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
        x = np.arange(len(metrics))
        w = 0.38
        b1 = ax.bar(x - w / 2, [100 * (f(sr) or 0) for _, f in metrics], w, color=BEFORE, edgecolor="white", linewidth=1.5, label="One-shot RAG")
        b2 = ax.bar(x + w / 2, [100 * (f(sa) or 0) for _, f in metrics], w, color=AFTER, edgecolor="white", linewidth=1.5, label="Tool-calling agent")
        _bar_labels(ax, b1, lambda v: f"{v:.0f}%")
        _bar_labels(ax, b2, lambda v: f"{v:.0f}%")
        ax.set_xticks(x, [m for m, _ in metrics])
        ax.set_ylim(0, 125)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(f"Quality ({sa['all']['questions']} gold questions)")
        ax.legend(loc="upper left", ncols=2)
        ax.grid(axis="x", visible=False)
        toks = [sr["all"]["mean_tokens"], sa["all"]["mean_tokens"]]
        b = ax2.bar(["RAG", "Agent"], toks, color=[BEFORE, AFTER], edgecolor="white", linewidth=1.5, width=0.55)
        _bar_labels(ax2, b, lambda v: f"{v:,.0f}")
        ax2.set_ylim(0, max(toks) * 1.25)
        ax2.set_title("Cost: tokens per question")
        ax2.grid(axis="x", visible=False)
        fig.suptitle(f"Agent vs one-shot RAG ({ag.get('model', '').split('/')[-1]})", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
        save_fig(fig, "bench_agent_vs_rag.png")

    lq = [r for r in results.get("llm_quant", {}).get("rows", []) if r.get("ok")]
    if lq:
        # 6. local LLM quantization: three small panels
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
        names = [r["quant"] for r in lq]
        colors = [AFTER if n == "Q4_K_M" else THIRD if n == "Q8_0" else BEFORE for n in names]
        for ax, key, title, fmt in ((axes[0], "file_gb", "Model size (GB)", lambda v: f"{v:.2f}"),
                                    (axes[1], "tokens_per_s", "Generation speed (tokens/s)", lambda v: f"{v:.1f}"),
                                    (axes[2], "accuracy", "Accuracy on gold questions (%)", lambda v: f"{v:.0f}%")):
            vals = [(r.get(key) or 0) * (100 if key == "accuracy" else 1) for r in lq]
            b = ax.bar(names, vals, color=colors, edgecolor="white", linewidth=1.5, width=0.6)
            _bar_labels(ax, b, fmt)
            ax.set_ylim(0, max(vals) * 1.25 if max(vals) else 1)
            ax.set_title(title, fontsize=10.5)
            ax.grid(axis="x", visible=False)
        fig.suptitle(f"Local LLM quantization: {results['llm_quant'].get('model', '')}", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
        save_fig(fig, "bench_llm_quant.png")
    return made


def save(results: dict) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    results["headlines"] = headlines(results)
    results["cv_lines"] = cv_lines(results["headlines"])
    results["finished_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    text = json.dumps(results, indent=1, ensure_ascii=False, default=str)
    (OUT_DIR / "results.json").write_text(text, encoding="utf-8")
    WEB_COPY.write_text(text, encoding="utf-8")


def main() -> None:
    from asrserve.bench.metrics import machine_info

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", help="a meeting recording for the decoding benchmark")
    ap.add_argument("--reference", help="optional correct transcript of --audio (adds true WER)")
    ap.add_argument("--models", default="tiny,base,small", help="Whisper sizes for the accuracy matrix")
    ap.add_argument("--decode-model", default="base")
    ap.add_argument("--clips", type=int, default=0, help="limit LibriSpeech clips (0 = all 73)")
    ap.add_argument("--repeats", type=int, default=2, help="timing repeats for the decoding benchmark (median)")
    ap.add_argument("--only", default="", help=f"comma list of sections: {','.join(SECTIONS)}")
    ap.add_argument("--skip", default="", help="comma list of sections to skip")
    ap.add_argument("--llm", action="store_true", help="include the local-LLM quantization study (~5 GB download)")
    ap.add_argument("--llm-repo", default="Qwen/Qwen2.5-1.5B-Instruct-GGUF")
    ap.add_argument("--llm-backend", choices=["llamacpp", "ollama"], default="llamacpp",
                    help="ollama: run the GGUF quantizations through a local Ollama server instead of llama-cpp-python")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--ollama-model", default="qwen2.5:1.5b-instruct")
    ap.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--agent-limit", type=int, default=0, help="limit questions per set in the agent eval")
    ap.add_argument("--pause", type=float, default=20.0, help="seconds between LLM questions (free-tier token limits)")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--quick", action="store_true", help="tiny+base, 15 clips, 3 agent questions per set")
    ap.add_argument("--fresh", action="store_true", help="start a new results file instead of updating the last one")
    ap.add_argument("--rescore", action="store_true", help="re-score stored agent answers with the current code, no LLM calls")
    args = ap.parse_args()
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.quick:
        args.models, args.clips, args.agent_limit, args.repeats = ["tiny", "base"], args.clips or 15, args.agent_limit or 3, 1

    wanted = [s for s in SECTIONS if (not args.only or s in args.only.split(",")) and s not in args.skip.split(",")]
    if "llm_quant" in wanted and not args.llm and "llm_quant" not in args.only.split(","):
        wanted.remove("llm_quant")

    previous = OUT_DIR / "results.json"
    results: dict[str, Any] = {}
    if previous.exists() and not args.fresh:
        results = json.loads(previous.read_text(encoding="utf-8"))  # re-running one section keeps the others
    results["machine"] = results.get("machine") if args.rescore and results.get("machine") else machine_info()
    results.setdefault("errors", {})
    if args.rescore:
        from asrserve.bench.agent_eval import rescore

        if results.get("agent"):
            rescore(results["agent"])
            log("Re-scored stored agent answers")
        wanted = []
        save(results)
    log(f"Machine: {results['machine'].get('cpu')}, CUDA devices: {results['machine'].get('cuda_devices')}")
    log(f"Sections: {', '.join(wanted)}")

    for name in wanted:
        log(f"=== {name} ===")
        t0 = time.perf_counter()
        try:
            results[name] = globals()[f"section_{name}"](args, results["machine"])
            results[name]["seconds"] = round(time.perf_counter() - t0, 1)
            results["errors"].pop(name, None)
        except Exception as exc:  # noqa: BLE001 -- keep going; report what failed
            results["errors"][name] = f"{type(exc).__name__}: {exc}"
            log(f"  skipped: {results['errors'][name]}")
        save(results)

    report = write_report(results)
    charts = write_charts(results)
    log(f"Wrote {OUT_DIR / 'results.json'}, {report}" + (f", {len(charts)} charts in {CHART_DIR}" if charts else ""))
    if results.get("cv_lines"):
        print("\nCV-ready lines:")
        for line in results["cv_lines"]:
            print(f"  - {line}")
    if shutil.which("git"):
        print("\nNext: git add benchmarks docs/images src/asrserve/web/static/benchmarks.json && git commit -m 'Benchmark results'")


if __name__ == "__main__":
    main()

"""Runs ONE quantization level of a local LLM (llama.cpp or Ollama, GGUF) and prints a JSON result.

Task: answer the 12 gold questions about the sample meeting with the transcript in the
prompt (no tools), scored with the same keyword check as the agent eval. Measures
answer accuracy, generation speed (tokens/s), prompt processing time, peak memory
and file size, so Q4 vs Q8 vs F16 can be compared on equal terms.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from asrserve.bench.metrics import PeakMemory

PROMPT = (
    "You answer questions about a meeting transcript. Answer in one or two short sentences, "
    "using only the transcript.\n\nTranscript:\n{transcript}\n\nQuestion: {question}\nAnswer:"
)


def correct(answer: str, expect: list[list[str]]) -> bool:
    text = answer.lower()
    return all(any(w.lower() in text for w in group) for group in expect)


def _ollama(base: str, path: str, body: dict | None = None, timeout: float = 600) -> dict:
    import urllib.request

    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def run_ollama(cfg: dict[str, Any]) -> dict[str, Any]:
    """Same task through a local Ollama server. Ollama picks CPU instructions at runtime,
    so it works where a prebuilt llama-cpp-python wheel needs AVX-512. num_gpu=0 keeps
    every quantization on the CPU so they're compared on equal terms."""
    base = cfg.get("ollama_url") or "http://127.0.0.1:11434"
    tag = cfg["model_tag"]
    options = {"temperature": 0, "num_predict": 80, "num_ctx": 4096, "stop": ["\n\n", "Question:"], "num_gpu": 0}
    t0 = time.perf_counter()
    first = _ollama(base, "/api/generate", {"model": tag, "prompt": "Say OK.", "stream": False, "options": options})
    load_s = first.get("load_duration", 0) / 1e9 or (time.perf_counter() - t0)
    rows, gen_tokens, gen_s, prompt_s = [], 0, 0.0, 0.0
    for q in cfg["questions"]:
        prompt = PROMPT.format(transcript=cfg["transcript"], question=q["q"])
        t = time.perf_counter()
        r = _ollama(base, "/api/generate", {"model": tag, "prompt": prompt, "stream": False, "options": options})
        total = time.perf_counter() - t
        text = r.get("response", "")
        gen_tokens += r.get("eval_count", 0)
        gen_s += r.get("eval_duration", 0) / 1e9
        prompt_s += r.get("prompt_eval_duration", 0) / 1e9
        rows.append({"q": q["q"], "answer": text.strip(), "correct": correct(text, q["expect"]), "seconds": round(total, 2)})
    size_b = next((m.get("size") for m in _ollama(base, "/api/tags").get("models", []) if m.get("name") == tag), None)
    loaded = next((m for m in _ollama(base, "/api/ps").get("models", []) if m.get("name") == tag), {})
    n = len(rows)
    return {
        "ok": True,
        "quant": cfg["quant"],
        "model": tag,
        "backend": "ollama (CPU)",
        "file_gb": round(size_b / 1e9, 2) if size_b else None,
        "load_s": round(load_s, 2),
        "accuracy": round(sum(r["correct"] for r in rows) / n, 3) if n else None,
        "tokens_per_s": round(gen_tokens / gen_s, 1) if gen_s else None,
        "prompt_s_avg": round(prompt_s / n, 2) if n else None,
        "seconds_per_answer": round(sum(r["seconds"] for r in rows) / n, 2) if n else None,
        "peak_memory_mb": round(loaded["size"] / 1e6, 1) if loaded.get("size") else None,
        "rows": rows,
    }


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    if cfg.get("backend") == "ollama":
        return run_ollama(cfg)
    questions = cfg["questions"]
    transcript = cfg["transcript"]
    path = Path(cfg["model_path"])
    with PeakMemory() as mem:
        t0 = time.perf_counter()
        if os.environ.get("ASRSERVE_BENCH_FAKE"):
            llm = None
        else:
            from llama_cpp import Llama

            llm = Llama(model_path=str(path), n_ctx=4096, n_threads=cfg.get("threads") or None, verbose=False)
        load_s = time.perf_counter() - t0
        rows, gen_tokens, gen_s, prompt_s = [], 0, 0.0, 0.0
        for q in questions:
            prompt = PROMPT.format(transcript=transcript, question=q["q"])
            t = time.perf_counter()
            if llm is None:
                text, n_out, first = (q["expect"][0][0] + " (fake)"), 8, 0.01
                time.sleep(0.01)
            else:
                first = None
                text, n_out = "", 0
                for chunk in llm(prompt, max_tokens=80, temperature=0.0, stop=["\n\n", "Question:"], stream=True):
                    if first is None:
                        first = time.perf_counter() - t  # prompt processing + first token
                    text += chunk["choices"][0]["text"]
                    n_out += 1
            total = time.perf_counter() - t
            first = first or total
            prompt_s += first
            gen_s += max(total - first, 1e-6)
            gen_tokens += max(n_out - 1, 0)
            rows.append({"q": q["q"], "answer": text.strip(), "correct": correct(text, q["expect"]), "seconds": round(total, 2)})
    n = len(rows)
    return {
        "ok": True,
        "quant": cfg["quant"],
        "model": cfg.get("model_name"),
        "file_gb": round(path.stat().st_size / 1e9, 2) if path.exists() else None,
        "load_s": round(load_s, 2),
        "accuracy": round(sum(r["correct"] for r in rows) / n, 3) if n else None,
        "tokens_per_s": round(gen_tokens / gen_s, 1) if gen_s else None,
        "prompt_s_avg": round(prompt_s / n, 2) if n else None,
        "seconds_per_answer": round(sum(r["seconds"] for r in rows) / n, 2) if n else None,
        "peak_memory_mb": round(mem.peak_mb, 1) if mem.available else None,
        "rows": rows,
    }


def main() -> None:
    cfg = json.loads(sys.stdin.read())
    try:
        result = run(cfg)
    except Exception as exc:  # noqa: BLE001
        result = {"ok": False, "quant": cfg.get("quant"), "error": f"{type(exc).__name__}: {exc}"}
    print("@@RESULT@@" + json.dumps(result))


if __name__ == "__main__":
    main()

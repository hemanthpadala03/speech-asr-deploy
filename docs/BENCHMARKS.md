# Benchmarks and evaluation

One command measures everything the project claims:

```powershell
pip install -e ".[dev,rag,bench]"
python scripts/benchmark_suite.py --audio "C:\path\to\meeting.mp3"
```

It takes about 15–25 minutes on a laptop CPU. Most of that is Whisper `small` in float32,
and the agent eval waiting between questions because of the free-tier token limits.
Results:

| File | What's in it |
|---|---|
| `benchmarks/results.json` | Every number, machine info, the headline comparisons |
| `benchmarks/RESULTS.md` | Readable tables, ending with CV-ready lines |
| `docs/images/bench_*.png` | Charts for the README |
| `src/asrserve/web/static/benchmarks.json` | Read by the web app's **Benchmarks** page |

Commit those files and redeploy. The live site's Benchmarks page then shows the measured numbers.

## Latest results (5 Dec 2026, i5-12450H laptop CPU + RTX 3050 4 GB)

Full tables: `benchmarks/RESULTS.md`. Raw numbers: `benchmarks/results.json`. The suite ran
twice on the same laptop that day; the table shows the second (complete) run, and the last
column shows the first run so the run-to-run spread is visible.

| Comparison | Before | After | Change | First run |
|---|---|---|---|---|
| Whisper base, float32 → int8 (CPU, 73 LibriSpeech clips) | RTF 0.337, 724 MB, WER 9.3% | RTF 0.243, 317 MB, WER 9.5% | 28% faster, 56% less memory, +0.2 pts WER | 31% faster, 52% less memory |
| Whisper small, float32 → int8 (CPU) | RTF 1.116, 2,033 MB, WER 7.3% | RTF 0.737, 658 MB, WER 7.0% | 34% faster, 68% less memory, no accuracy loss | 32% faster, 69% less memory |
| Whisper base → small (int8, CPU) | WER 9.5% | WER 7.0% | 26% fewer word errors, 3.0× the processing time | same |
| CPU int8 → GPU float16 (Whisper base) | RTF 0.243 | RTF 0.042 | 83% faster | 83% faster |
| 4-min meeting: sequential → batched ×8 + greedy (base, CPU) | 20.4 s (RTF 0.086) | 9.0 s (RTF 0.038) | 56% faster, 97.4% same words | 61% faster |
| Same meeting on the GPU (float16, batched) | 20.4 s | 2.1 s | 90% faster, 97.4% same words | 91% faster |
| Keyword → hybrid retrieval (12 gold questions) | recall@1 75%, MRR 0.88 | recall@1 83%, MRR 0.92 | +8 pts recall@1 | same (deterministic) |
| One-shot RAG → agent (16 gold questions, gpt-oss-120b) | 100% correct, 741 tokens, 0.88 s | 94% correct, 3,151 tokens, 1.53 s | −1 question, 4.3× tokens | RAG 88%, agent 94%, 4.8× tokens |

How to read these numbers:
- **Absolute WER is higher than published LibriSpeech figures.** The normaliser here only
  lowercases, strips punctuation and maps small number words. Whisper's official
  normaliser also handles spelling variants and contractions. Every configuration uses the
  same normaliser, so the comparisons hold.
- **Speed numbers move between runs** (the laptop was faster overall in the second run:
  baseline meeting 20.4 s vs 30.2 s), but the relative gains stay in a narrow band:
  int8 28–31% faster, batched + greedy 56–61% faster, GPU 83% faster.
- **Silence skipping saves almost nothing on this recording**, because the talk has 5.5 s of
  silence in 4 minutes. Recordings with long pauses gain more. Batching and greedy search
  give the speed-up.
- **Agent vs RAG: no consistent accuracy winner on lookup questions.** Over two runs the
  agent scored 94% both times and RAG 88% and 100%: each gap is one question out of 16,
  inside the run-to-run noise of the LLM. The RAG baseline searches all meetings too, so it
  also answers the cross-meeting questions. The agent costs 4.3–4.8× the tokens and about
  0.6 s more. Its value is planning several lookups, structured action items and actions
  (drafts), not single-fact lookups, which is why the small-talk shortcut and answer cache
  matter, and why routing simple questions to one-shot RAG is the obvious next step.
- **Citations:** both modes cite the exact gold line in 94% of answers, and 100% of their
  citations match a real transcript line.

## What is measured

| Section | Question it answers | How |
|---|---|---|
| `asr_accuracy` | How much accuracy does a smaller or quantized Whisper cost, and what does it save? | tiny / base / small × int8 / float32 (float16 and int8_float16 too if a GPU is found). Word error rate on 73 LibriSpeech clips with human transcripts. Real-time factor, load time, peak memory |
| `asr_decoding` | What do silence skipping and batching do on a real meeting? | The same recording with sequential decoding, then + voice activity detection, then + batched ×8, then + beam 1. Time and speed-up against the baseline, silence removed, and agreement with the baseline transcript (1 − WER between the two outputs) |
| `retrieval` | Does hybrid search find the answer more often than keyword search? | recall@1/2/4 and MRR on 12 gold questions with known answer lines |
| `agent` | Is the agent better than plain RAG? | Same LLM, same index, same scoring, on 12 single-meeting and 4 cross-meeting questions: correct answers, citations of the right line, valid citations, latency, model calls, tokens |
| `llm_quant` (optional, `--llm`) | What does 4-bit quantization cost a local LLM? | Qwen2.5-1.5B-Instruct as GGUF Q4_K_M / Q8_0 / F16 via llama.cpp: accuracy on the gold questions (transcript in the prompt), tokens/s, peak memory, file size |

How the measurements are kept fair:
- **One process per configuration.** Every Whisper and LLM configuration runs in its own
  subprocess, so memory numbers and caches don't carry over between configurations.
- **Warm-up.** The first transcription in each process is a warm-up and isn't timed.
  `--repeats` takes the median of several runs.
- **One model for the agent eval.** The fallback model is switched off, and the eval waits
  out rate limits instead of switching models.
- **Partial results are kept.** Each section is saved as soon as it finishes. A failing
  section is recorded under `errors` and the rest still run. Re-running one section
  (`--only agent`) keeps the others' results.

## Options

```powershell
python scripts/benchmark_suite.py --quick --audio talk.mp3       # small run (tiny+base, 15 clips) to test the setup
python scripts/benchmark_suite.py --only asr_decoding --audio talk.mp3
python scripts/benchmark_suite.py --skip agent --audio talk.mp3  # no LLM key needed
python scripts/benchmark_suite.py --models tiny,base,small,medium --audio talk.mp3
python scripts/benchmark_suite.py --reference talk.txt --audio talk.mp3   # adds true WER on your own recording
```

## GPU (optional)

`machine_info` reports how many CUDA GPUs CTranslate2 sees. If there's at least one, the
accuracy and decoding sections add GPU rows automatically. On Windows, with an NVIDIA
driver installed:

```powershell
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

The worker adds those DLL folders to the search path itself. With conda, use
`conda install -c nvidia cuda-runtime cudnn` instead. If no GPU is found, the GPU rows are
skipped and the CPU numbers are unaffected.

## Local LLM quantization (optional)

```powershell
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python scripts/benchmark_suite.py --only llm_quant --llm
```

This downloads about 5 GB of GGUF files (Q4_K_M ≈ 1 GB, Q8_0 ≈ 1.6 GB, F16 ≈ 3 GB) into
the Hugging Face cache. To use a different model: `--llm-repo <user>/<repo>-GGUF`.

## Analysis notebook

`notebooks/benchmark_analysis.ipynb` loads `results.json` with pandas and queries it with
DuckDB (SQL):
- int8 vs float32 per model
- the speed/accuracy Pareto front
- agent vs RAG per question set, and the questions only the agent got right
- the LLM quantization table
- live usage from `python scripts/export_usage.py`: tokens and p50/p95 latency by number of tool calls.

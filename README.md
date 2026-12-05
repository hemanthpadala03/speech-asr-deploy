# asrserve: ask your meetings

Upload or record a meeting. Whisper transcribes it on a CPU with timestamps, and a
tool-calling agent answers questions about it and about earlier meetings. Every
claim in an answer cites the moment it was said, like `[01:22]` or `[M1 03:12]`,
and every citation is checked against the transcript before you see it.

**Live demo:** https://asrserve-407294227048.europe-west1.run.app (see [docs/DEPLOY.md](docs/DEPLOY.md))

```
audio ─► faster-whisper (int8, VAD, batched) ─► timestamped segments ─► meeting store (JSON)
                                                                         │
           question ─► agent loop ─► tools: search (BM25 + embeddings, RRF), read range,
                         │                  action items, summary, save draft
                         └─► answer + [mm:ss] citations, validated ─► web app (click to hear)

           Claude / Cursor / VS Code ─► MCP (/mcp or stdio) ─► the same tools, read-only
```

## What it does

- **Transcribe on CPU.** faster-whisper (CTranslate2, int8). Pick tiny, base, small,
  medium or large-v3-turbo per upload. Voice activity detection skips silence. Batched mode
  decodes several 30-second chunks in parallel. Every run records its audio length,
  processing time and real-time factor.
- **Ask questions with citations.** A tool-calling agent (Groq, OpenAI or any
  OpenAI-compatible API) searches the transcript, reads exact time ranges, pulls action
  items and saves follow-up drafts. Each step is streamed to the UI.
- **Remember across meetings.** Meetings are numbered M1, M2… The agent can search all of
  them and check earlier action items against later meetings ("did James send the data he
  promised?"), citing both.
- **Use it from Claude, Cursor or VS Code (MCP).** The same tools are also a Model Context
  Protocol server: read-only, at `/mcp` on the live site or over stdio locally. The home page
  shows each visitor a personal link. See [docs/MCP.md](docs/MCP.md).
- **Hybrid retrieval.** BM25 for names and numbers plus a quantized ONNX embedding model
  (bge-small via fastembed) for paraphrases, merged with reciprocal rank fusion.
- **Cheap by design.** Small talk never reaches the LLM. Repeated questions come from a cache
  that clears itself when meetings change. Rate limits are waited out or sent to a fallback model.
  Every answer reports its tokens and time, and `/api/stats` shows what the shortcuts saved.
- **Ready for a public demo.** Each browser gets its own workspace. Uploads and questions
  are rate-limited per IP, recordings have a length cap, and everything runs in one Docker
  image with both models baked in.

## Run it locally

```bash
pip install -e ".[dev,rag]"     # rag = hybrid retrieval (fastembed); optional
cp env.example .env             # add GROQ_API_KEY (free at console.groq.com/keys)
uvicorn asrserve.api.serve:app --port 8000
# http://localhost:8000       web app
# http://localhost:8000/docs  REST API
```

Or with Docker:

```bash
docker compose -f docker/docker-compose.yml up --build
```

Click **Try the sample series** to load two typed meetings (a kickoff and a check-in a week
later) and press **Check follow-ups**.

## Measure it

```bash
pip install -e ".[dev,rag,bench]"
python scripts/benchmark_suite.py --audio meeting.mp3   # everything, about 20 min on a laptop
pytest -q                                               # 82 tests, mocked, no network
```

The suite measures:
- Whisper tiny/base/small × int8/float32 (plus GPU if present): word error rate on LibriSpeech, speed, memory
- silence skipping and batched decoding on a real meeting
- keyword vs hybrid retrieval
- the agent vs one-shot RAG
- optionally, 4-bit / 8-bit / 16-bit local LLMs.

Latest run (i5-12450H laptop, RTX 3050):

| | Result |
|---|---|
| Whisper int8 vs float32 | 28% faster, 56% less memory, +0.2 pts WER (base) |
| Batched decoding on a 4-min meeting | 56% faster on CPU, 90% faster on the GPU, 97% same words |
| Hybrid vs keyword retrieval | recall@1 75% → 83%, MRR 0.88 → 0.92 |
| Agent vs one-shot RAG | 94% vs 100% correct (88% in an earlier run), 94% exact-line citations, 4.3× tokens |
| Small talk + answer cache | 54% fewer tokens on a typical three-question session |

It writes `benchmarks/RESULTS.md` with CV-ready before → after numbers, the charts below, and
the data for the web app's **Benchmarks** page, which draws the same results as interactive
charts. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md), and the pandas + DuckDB analysis in
[`notebooks/benchmark_analysis.ipynb`](notebooks/benchmark_analysis.ipynb).

### Results in charts

**Quantization.** int8 weights cut processing time by a quarter to a third and memory by
43–68%, with word error rate within 0.4 points of float32.

![int8 vs float32 on CPU](docs/images/bench_quantization.png)

**Speed vs accuracy.** Every Whisper configuration tested. Larger models make fewer errors;
the GPU moves every model left, to 12–31× faster than real time.

![Whisper speed vs accuracy](docs/images/bench_speed_vs_accuracy.png)

**Decoding pipeline.** On a real 4-minute meeting, batched decoding with greedy search more
than halves processing time on CPU while keeping 97% of the words identical.

![Decoding settings on a real meeting](docs/images/bench_decoding.png)

**Retrieval.** Adding embeddings to BM25 puts the right passage first more often.

![Keyword vs hybrid retrieval](docs/images/bench_retrieval.png)

**Agent vs one-shot RAG.** Equal quality on lookup questions within run-to-run noise; the agent
costs about 4× the tokens, which is why simple questions are served from the cache or the
small-talk shortcut.

![Agent vs one-shot RAG](docs/images/bench_agent_vs_rag.png)

## Repository map

| Path | What's there |
|---|---|
| `src/asrserve/inference/` | Whisper wrapper: VAD, batched decoding, timings, a bounded cache of loaded models |
| `src/asrserve/meetings/` | Meeting store (per-workspace JSON plus audio), chunking, BM25, embeddings, RRF, cross-meeting index |
| `src/asrserve/agents/meeting_agent.py` | The agent loop, tools, guardrails, citation checking, retries on malformed tool calls |
| `src/asrserve/agents/` | Provider-agnostic LLM client, versioned prompts, assistant config, prompt eval harness |
| `src/asrserve/mcp_server.py` | MCP server: the meeting tools for Claude, Cursor and VS Code (stdio, or `/mcp` over HTTP) |
| `src/asrserve/api/` | FastAPI: `/api/*` for the web app, plus the original `/transcribe` and `/agent/*` routes, `/health`, `/metrics` |
| `src/asrserve/web/static/` | The web app: plain HTML, CSS and JavaScript, no build step |
| `docker/` | Image with both models pre-downloaded, compose file |
| `scripts/deploy_cloudrun.sh`, `cloudbuild*.yaml` | One-command deploy to Google Cloud Run, and continuous deployment on every push |
| `infra/terraform/`, `automations/n8n/` | AWS ECS Fargate design and an n8n Slack workflow (designed, not applied) |
| `src/asrserve/bench/`, `scripts/benchmark_suite.py`, `notebooks/` | Benchmark suite, eval workers, analysis notebook |
| `docs/` | [Benchmarks](docs/BENCHMARKS.md), [agent design](docs/AGENT.md), [MCP server](docs/MCP.md), [cost and latency](docs/COST_AND_LATENCY.md), [deployment](docs/DEPLOY.md), [architecture](docs/ARCHITECTURE.md), [prompt engineering](docs/PROMPT_ENGINEERING.md), [runbook](docs/OPERATIONS_RUNBOOK.md) |

## Configuration

All settings are environment variables (see `env.example`). The ones that matter most:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER`, `GROQ_API_KEY` | `groq` | LLM for the agent, summary and action items |
| `AGENT_MODEL` | provider default | e.g. `llama-3.3-70b-versatile` if tool calls fail with gpt-oss |
| `ASR_MODEL_SIZE`, `ASR_ALLOWED_MODELS` | `base`, all | Default Whisper size and the choices in the UI |
| `MEETINGS_DIR` | `data/meetings` | Where meetings and recordings are stored |
| `MAX_AUDIO_MINUTES`, `UPLOADS_PER_HOUR`, `QUESTIONS_PER_HOUR` | off | Public-demo limits |

## Known gaps

- No speaker diarization yet. Names come from self-introductions or typed transcripts.
- No PII redaction before transcripts reach the LLM provider. Don't use it on confidential calls.
- No user accounts. Workspaces are random browser ids, which keeps visitors apart but isn't authentication.
- JSON files and in-memory indexes suit tens of meetings per workspace. For more, use Postgres + pgvector.

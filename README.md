# asrserve: ask your meetings

Upload or record a meeting. Whisper transcribes it on a CPU with timestamps, and a
tool-calling agent answers questions about it and about earlier meetings. Every
claim in an answer cites the moment it was said, like `[01:22]` or `[M1 03:12]`,
and every citation is checked against the transcript before you see it.

**Live demo:** `https://<your-cloud-run-url>` (see [docs/DEPLOY.md](docs/DEPLOY.md))

```
audio ─► faster-whisper (int8, VAD, batched) ─► timestamped segments ─► meeting store (JSON)
                                                                         │
           question ─► agent loop ─► tools: search (BM25 + embeddings, RRF), read range,
                         │                  action items, summary, save draft
                         └─► answer + [mm:ss] citations, validated ─► web app (click to hear)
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
pytest -q                                          # 69 tests, mocked, no network
python scripts/eval_retrieval.py                   # recall@k / MRR of transcript search
python scripts/eval_agent.py                       # agent: correctness, citations, latency (uses the LLM)
python scripts/benchmark_asr.py talk.mp3           # Whisper: sequential vs VAD vs batched
```

Keyword retrieval alone, on the 12-question gold set: recall@1 75%, recall@2 100%, MRR 0.88.
Whisper base, int8, laptop CPU: a 239 s talk in 22.6 s (real-time factor 0.095).
Whisper small: 67.3 s (0.28). See [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md).

## Repository map

| Path | What's there |
|---|---|
| `src/asrserve/inference/` | Whisper wrapper: VAD, batched decoding, timings, a bounded cache of loaded models |
| `src/asrserve/meetings/` | Meeting store (per-workspace JSON plus audio), chunking, BM25, embeddings, RRF, cross-meeting index |
| `src/asrserve/agents/meeting_agent.py` | The agent loop, tools, guardrails, citation checking, retries on malformed tool calls |
| `src/asrserve/agents/` | Provider-agnostic LLM client, versioned prompts, assistant config, prompt eval harness |
| `src/asrserve/api/` | FastAPI: `/api/*` for the web app, plus the original `/transcribe` and `/agent/*` routes, `/health`, `/metrics` |
| `src/asrserve/web/static/` | The web app: plain HTML, CSS and JavaScript, no build step |
| `docker/` | Image with both models pre-downloaded, compose file |
| `scripts/deploy_cloudrun.sh`, `cloudbuild*.yaml` | One-command deploy to Google Cloud Run, and continuous deployment on every push |
| `infra/terraform/`, `automations/n8n/` | AWS ECS Fargate design and an n8n Slack workflow (designed, not applied) |
| `docs/` | [Agent design](docs/AGENT.md), [cost and latency](docs/COST_AND_LATENCY.md), [deployment](docs/DEPLOY.md), [architecture](docs/ARCHITECTURE.md), [prompt engineering](docs/PROMPT_ENGINEERING.md), [runbook](docs/OPERATIONS_RUNBOOK.md) |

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

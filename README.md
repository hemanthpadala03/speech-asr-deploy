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
- **Live transcription (streaming).** The **Live** page sends microphone audio over a WebSocket
  in 100 ms frames; the server re-decodes a growing buffer with Whisper and only commits words
  that two consecutive decodes agree on (LocalAgreement-2), so the grey tail can still change
  but black text is final. Benchmarked against a native streaming model (Emformer RNN-T), below.
- **Who spoke when (speaker diarization).** Uploads can be labelled "Speaker 1, Speaker 2…":
  pyannote segmentation + a speaker-embedding model + clustering, all ONNX on CPU (sherpa-onnx,
  no torch). Each transcript segment gets the speaker who talks most during it. Talk time per
  speaker is shown and is a tool for the agent.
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

## Streaming: latency vs accuracy

`python scripts/streaming_bench.py` replays 73 LibriSpeech clips (8 min) in simulated real time on
the i5-12450H laptop CPU and measures, per word, how long after it was spoken it became final.

| Configuration | WER | Median word lag | p90 word lag | Real-time factor |
|---|---|---|---|---|
| Whisper base.en, whole clip (offline) | 9.3% | n/a | n/a | 0.15 |
| Whisper base.en streaming, decode every 0.5 s | 11.7% | 11.1 s | 24.5 s | 3.08 |
| Whisper base.en streaming, every 1 s | 10.2% | 3.2 s | 9.7 s | 1.37 |
| Whisper base.en streaming, every 2 s | 10.6% | 3.7 s | 5.6 s | 0.55 |
| Whisper small.en, whole clip (offline) | 5.7% | n/a | n/a | 0.43 |
| Whisper small.en streaming, every 1 s | 6.7% | 14.5 s | 40.3 s | 3.90 |
| Emformer RNN-T (torchaudio), 160 ms segments | 7.5% | 0.25 s | 0.27 s | 0.58 |

![Streaming latency vs accuracy](docs/images/streaming_latency_wer.png)

What this shows:
- Streaming costs Whisper about 1-2 WER points against decoding the whole clip.
- Whisper was trained on 30-second windows, so streaming means decoding the same audio again and
  again. Decoding more often only lowers latency while the CPU keeps up: below 2 s steps
  (real-time factor above 1) the decoder falls behind and the lag grows through the clip
  (11 s median at 0.5 s steps). The live demo therefore decodes every 2 s.
- A model built for streaming (Emformer RNN-T, trained on LibriSpeech) gives words a quarter of a
  second after they are spoken, at a WER between Whisper base and small. The catch: it is trained
  on read audiobooks only and needs PyTorch, which would triple the image size, so the demo keeps
  Whisper and this stays a measured comparison.

Full table with first-word time and finalisation time: [benchmarks/streaming/RESULTS.md](benchmarks/streaming/RESULTS.md).

## Speaker diarization: who spoke when

`python scripts/diarization_bench.py` (laptop CPU, i5-12450H). DER = missed speech + false alarm
+ speaker confusion as a share of speech, overlap scored, no collar unless stated.

**Synthetic conversations.** 2-6 LibriSpeech test-clean speakers taking turns (12+ turns each).
Speakers are split in half: 16 conversations from one half chose the model and the clustering
threshold, 40 conversations (66 min) from the other half are the test.

| Speaker-embedding model | DER, speaker count given | DER, count estimated | Count right | Real-time factor |
|---|---|---|---|---|
| NeMo TitaNet-small (selected on dev) | 12.5% | 12.7% | 98% | 0.14 |
| NeMo TitaNet-large | 12.1% | 12.4% | 92% | 0.31 |
| WeSpeaker ResNet34 | 15.8% | 17.8% | 65% | 0.28 |
| WeSpeaker CAM++ | 30.9% | 33.4% | 35% | 0.17 |

![Diarization error by speaker count and error type](docs/images/diarization_der.png)

**Real meetings (AMI).** All 16 AMI test meetings (9.1 h, Mix-Headset), standard `only_words`
reference, scored in the UEM, no collar:

| | DER | Miss | False alarm | Confusion |
|---|---|---|---|---|
| Speaker count given | 20.9% | 8.9% | 4.3% | 7.7% |
| Speaker count given, 0.25 s collar | 14.4% | | | |
| Speaker count estimated | 31.0% | | | |

For scale, pyannote's own speaker-diarization-3.1 reports 18.8% on the same setup with the count
estimated; this pipeline uses the same segmentation model but simpler clustering.

**Who said what.** Whisper base.en transcribes 3-speaker conversations; cpWER (concatenated
minimum-permutation WER, the CHiME-6 meeting metric) counts a word as wrong if it is attributed
to the wrong person.

| Overlap | Plain WER | cpWER, true turns, per segment | per word | cpWER, diarized, per segment | per word |
|---|---|---|---|---|---|
| 0% | 3.7% | 3.7% | 4.1% | 12.3% | 13.5% |
| 3% | 7.1% | 7.6% | 10.6% | 14.7% | 19.1% |

What this shows:
- On read speech the pipeline gets the number of speakers right 98% of the time; most of the
  remaining DER is boundary placement (a 0.25 s collar removes a third of it on AMI).
- The speaker-count threshold tuned on clean read speech does not transfer to meetings: on AMI it
  finds 8-23 speakers instead of 3-4 and DER rises from 21% to 31%. Giving the count fixes it,
  so the upload form offers it. Tuning on in-domain meeting data is the obvious next step.
- I expected splitting Whisper segments at speaker changes using word timestamps to help. It made
  things worse in every setting: the timestamps drift near turn boundaries, so the app labels whole
  segments instead.
- Attributing words to speakers costs about 9 WER points on top of recognition (3.7% to 12.3%).
- Noise up to 10 dB SNR barely matters; at 0 dB DER rises to 17%. The synthetic overlap is low
  (at most 13% of speech), so the overlap sweep is weak evidence; AMI is the better test of that.

Full tables: [benchmarks/diarization/RESULTS.md](benchmarks/diarization/RESULTS.md).

## Repository map

| Path | What's there |
|---|---|
| `src/asrserve/inference/` | Whisper wrapper: VAD, batched decoding, timings, a bounded cache of loaded models |
| `src/asrserve/streaming/` | LocalAgreement-2 streaming over Whisper, Emformer RNN-T baseline, real-time replay simulator; WebSocket at `/ws/stream` |
| `src/asrserve/diarization/` | Speaker diarization (sherpa-onnx), DER and cpWER metrics, synthetic conversation builder, LibriSpeech/AMI loaders |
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

- Speaker labels come from voice clustering ("Speaker 1"), not names; the agent maps them to names only when people introduce themselves. On real meetings, give the number of speakers: estimated counts over-split (see the diarization benchmark).
- Live transcription handles one stream at a time on the demo (2 CPUs) and caps a session at 60 s.
- No PII redaction before transcripts reach the LLM provider. Don't use it on confidential calls.
- No user accounts. Workspaces are random browser ids, which keeps visitors apart but isn't authentication.
- JSON files and in-memory indexes suit tens of meetings per workspace. For more, use Postgres + pgvector.

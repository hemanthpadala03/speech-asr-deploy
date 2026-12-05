# Ask your meetings: retrieval + agent

The web app's **Ask** tab answers questions about a transcribed meeting. Every
claim in an answer carries a timestamp like `[01:22]`; clicking it jumps the
audio and the transcript to that line, so the answer can be checked by ear.

## Flow

```
audio ──► faster-whisper (VAD, int8 CPU) ──► segments [start, end, text, confidence]
                                               │
                                               ▼
                         MeetingStore (one JSON file per meeting)
                                               │
                         chunk: ~80 words, 1-segment overlap, keeps timestamps
                                               │
                     ┌─────────────────────────┴─────────────────────────┐
                 BM25 (keyword)                               bge-small embeddings (ONNX, CPU)
                     └──────────── reciprocal rank fusion (k=60) ────────┘
                                               │
question ──► agent loop (max 6 rounds) ──► tools ──► answer + [mm:ss] citations
                │                                        │
                └── every step streamed to the UI ───────┴── citations checked against the transcript
```

## Why an agent and not a one-shot RAG chain

A RAG chain retrieves once and answers once. Questions like *"what did the
client ask for, and who agreed to deliver it by when?"* need several lookups:
search for the request, read the lines around it, check the action items. The
agent decides those steps itself, with these tools:

| Tool | What it does |
|---|---|
| `search_transcript(query, k, meeting)` | Hybrid search over the current meeting, one earlier meeting (`M1`) or all of them (`all`) |
| `read_transcript(start, end, meeting)` | Exact lines in a time range (context around a hit), capped at 3 min |
| `get_action_items(meeting)` | Structured action items (task, owner, due, timestamp). `previous` = every earlier meeting. Cached per meeting |
| `get_summary(meeting)` | Meeting summary, cached per meeting |
| `save_follow_up_draft(to, subject, body)` | The one action that changes state. Saves a draft, never sends |

## Memory across meetings

Every meeting is a JSON file in `MEETINGS_DIR` (default `data/meetings/`). It holds the
transcript, timings, cached summary and action items, saved drafts and every question
asked with its answer. Meetings get short refs by date (`M1` = oldest), and the agent's
system prompt lists them all.

Two kinds of memory answer "did James send what he promised last week?":

1. **Structured.** Action items are extracted once per meeting, each with the timestamp
   where it was agreed (prompt `action_items_v2`).
2. **Searchable.** One index over every meeting's chunks (`CorpusIndex`). BM25 runs across
   all of them so scores are comparable, and each meeting's embeddings are reused, not recomputed.

The agent calls `get_action_items(meeting="previous")`, searches the current meeting for
each item, and answers with a status per item. It cites both meetings:
`promised [M1 01:22], 11 of 12 months sent [00:12]`. Both kinds of citation are validated
against the right transcript. In the UI, clicking an `M1` citation opens that meeting at
that moment.

The sample is a two-meeting series (kickoff, then a check-in a week later), so this can be
shown without recording anything.

## Cheap paths before the agent

Every agent answer costs at least one LLM call: about 1,000 tokens of system prompt and
tool definitions, before any transcript. Two shortcuts run first
(`agents/shortcuts.py`):

| Path | When | Cost |
|---|---|---|
| Small talk | "hi", "thanks", "ok", "bye" (exact phrases, after normalising) | Fixed reply. No model call, and it doesn't count against the rate limit |
| Answer cache | Same question (case and punctuation ignored) about the same meeting, with the same set of meetings in the workspace | Stored answer and its citations in milliseconds. The UI shows the tokens saved and an "Ask again" button |
| Agent | Everything else | 2–5 model calls |

How the cache works:
- **Where it lives:** in each meeting's Q&A log, so it survives restarts.
- **What it remembers:** the workspace's meeting list at the time of the answer. Adding or
  removing a meeting invalidates every cached answer, because cross-meeting answers could change.
- **Follow-ups:** questions like "what did he promise?" are keyed together with the question they
  follow, so they're only reused in the same context.
- **What's never cached:** answers that saved a draft (repeating the question should save
  another draft), and answers with any citation that didn't match the transcript.

## Guardrails

- **Step limit.** After `AGENT_MAX_STEPS` tool rounds the model must answer with tools disabled.
- **Tool errors don't crash the run.** Bad arguments or exceptions go back to the model as text, so it can retry or say it couldn't find the answer.
- **Bounded tool output.** Results are clipped before going back into the prompt.
- **Grounding check.** Every `[mm:ss]` in the answer is matched to a real transcript line. The UI strikes through citations that don't match, and the eval reports the share that do.
- **No side effects without a human.** Drafts are saved for review. Nothing is sent.

## Design choices worth defending

- **Hybrid retrieval.** BM25 catches exact names and numbers ("18%", "James", "SKU"). Embeddings catch paraphrases ("who is doing the data pull?"). RRF merges the two rankings without calibrating their scores against each other.
- **Small, quantised, CPU-only models.** Whisper int8 through CTranslate2, plus bge-small as an ONNX model through fastembed. No torch in the image, so it fits Cloud Run's free tier. Both models are baked into the Docker image at build time.
- **Timestamps survive every step.** Segment, then chunk, then tool output, then citation, then audio seek. Answers stay checkable.
- **Streaming events (NDJSON).** The UI shows each tool call as it happens, which matters when one answer takes three model calls.
- **Plain JSON storage.** It's behind a three-method interface (`save` / `get` / `list`), so moving to Postgres + pgvector is a contained change.

## Evals

| Script | Measures | Needs |
|---|---|---|
| `scripts/eval_retrieval.py` | recall@1/2/4 and MRR on 12 gold questions, BM25 vs hybrid | nothing (offline) |
| `scripts/eval_agent.py` | correct answers (keyword facts), cites a gold line, citation grounding, latency, calls, tokens | LLM key |
| `tests/test_meetings_agent.py` | agent loop, step limit, tool errors, API streaming, retrieval regression guard | nothing (runs in CI) |

Keyword retrieval on the sample meeting, measured here: recall@1 75%, recall@2 100%, MRR 0.88.

## Known gaps

- **No speaker diarization yet.** Uploaded audio has no speaker names, only the typed sample does. pyannote is the planned next step.
- **Plain JSON and in-memory indexes.** Fine for tens of meetings. For thousands, move to Postgres + pgvector and an action-item table.
- **Small eval set.** Keyword scoring is cheap but coarse. An LLM-as-judge faithfulness score would be the next eval.

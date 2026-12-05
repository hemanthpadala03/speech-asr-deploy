# What a question costs, and what the shortcuts save

## Where the numbers come from

Every answer carries its own accounting, measured on the server:

| Field | Meaning |
|---|---|
| `route` | `agent`, `cache` or `small_talk` |
| `llm_calls`, `tool_calls` | Model round trips and tool executions for this answer |
| `input_tokens`, `output_tokens` | As reported by the LLM provider, summed over all calls |
| `latency_ms` | Question received to answer ready, server side |
| `retries`, `rate_limit_waits` | Malformed tool calls retried; 429s waited out |

The numbers are collected in three places:
- **Per answer:** the line under each answer in the web app.
- **Per workspace:** `GET /api/stats`, shown as "What questions cost here" in the library.
- **Whole server:** Prometheus on `/metrics`: `asrserve_questions_total{route}`,
  `asrserve_llm_tokens_used_total`, `asrserve_llm_tokens_saved_total`,
  `asrserve_llm_calls_total`, `asrserve_answer_seconds{route}`, `asrserve_transcription_seconds`.

How savings are counted:
- **Cache hit:** exactly the tokens, model calls and time the original answer took. They're
  stored with the cached answer.
- **Small talk:** one model call avoided. The tokens are estimated as the workspace's average per model call.

## Observed on the live demo (Groq `openai/gpt-oss-120b`, December 2026)

| Question type | Tool calls | Model calls | Time | Tokens |
|---|---|---|---|---|
| Off-topic request, no tools ("can you give me code…") | 0 | 1 | 1.0 s | 1,064 |
| Simple lookup ("what is ASR?") | 2 | 3 | 2.1 s | 5,928 |
| Numbers mentioned, as a table | 1 | 2 | 2.7 s | 3,323 |
| Speaker identification | 1 | 2 | 1.8 s | 2,889 |
| Multi-part question with retries | 4 | 5 | 26.6 s | 13,196 |

The smallest possible agent answer costs about **1,000 tokens**: the system prompt, the five
tool definitions and the meeting list, before any transcript text. A "hi" sent to the agent
costs that much. The small-talk shortcut costs 0.

## Why it matters on the free tier

Groq's free tier allowed **8,000 tokens per minute** for `gpt-oss-120b`, according to the
429 error the demo hit. Typical answers use 3,000–6,000 tokens, so two visitors asking at
the same time already exceed it. What the app does about it:

1. **Small-talk shortcut:** greetings, thanks and acknowledgements never reach the model.
2. **Answer cache:** repeated questions return in milliseconds at zero tokens. The cache is
   cleared automatically when the workspace's meetings change.
3. **Rate-limit handling:** if the provider asks for a wait of 8 s or less, the app waits.
   Otherwise it switches to the fallback model (`AGENT_FALLBACK_MODEL`, default
   `openai/gpt-oss-20b`), which has its own per-model limit. If that's also limited, the
   user sees "wait about a minute", not a raw error.
4. **Smaller prompts:** tool results are clipped at 3,000 characters, the chat history is
   limited to the last 4 messages, and the meeting list to the last 20 meetings.
5. **Per-IP limits** (`QUESTIONS_PER_HOUR`): one visitor can't use up everyone's quota.

## Example: three questions in one workspace

The question types and token counts are the ones observed on the live demo above: "hi",
then a simple lookup, then the same lookup again.

| | Model calls | Tokens | Waiting |
|---|---|---|---|
| Without shortcuts | 1 + 3 + 3 = 7 | 1,064 + 5,928 + 5,928 = 12,920 | 1.0 + 2.1 + 2.1 s |
| With shortcuts | 0 + 3 + 0 = 3 | 5,928 | 2.1 s |
| Saved | 4 (57%) | 6,992 (54%) | 3.1 s |

The accounting is checked by `tests/test_meetings_agent.py::test_usage_stats_measure_savings`.
To see it on the live site: say "hi", ask a question twice, then open `/api/stats`.

## Transcription cost

Measured with `scripts/benchmark_suite.py` on an i5-12450H laptop (RTX 3050 4 GB), using the
same 4-minute meeting:

| Setup (Whisper base) | Processing | Real-time factor | Same words as baseline |
|---|---|---|---|
| Sequential, no VAD, beam 5 (baseline) | 20.4 s | 0.086 | 100% |
| + voice activity detection (5.5 s of silence removed) | 20.9 s | 0.087 | 97.2% |
| + batched ×8 | 12.3 s | 0.052 | 97.4% |
| + batched ×8, beam 1 | 9.0 s | 0.038 | 97.4% |
| GPU float16, batched ×8 | 2.1 s | 0.009 | 97.4% |

Quantization (73 LibriSpeech clips): int8 instead of float32 runs Whisper base 28% faster
with 56% less memory, and Whisper small 34% faster with 68% less memory. The word error
rate changes by at most 0.3 points. An earlier run the same day gave 31% / 52% and 32% / 69%,
and 61% for batched + greedy decoding. Details are in [BENCHMARKS.md](BENCHMARKS.md).

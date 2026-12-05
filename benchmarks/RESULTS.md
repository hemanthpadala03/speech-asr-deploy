# Benchmark results (2026-12-05)

Machine: 12th Gen Intel(R) Core(TM) i5-12450H, 12 cores, 16.9 GB RAM, Windows 10, CUDA devices: 1. faster-whisper 1.2.1, CTranslate2 4.9.1.

## CV-ready lines

- Quantized Whisper to int8 (CTranslate2): 28% faster CPU transcription and 56% less memory, word error rate 9.3% → 9.5% on LibriSpeech.
- Benchmarked Whisper sizes: small cuts word error rate 26% vs base (9.5% → 7.0%) at +203% processing time.
- GPU (float16) transcription 83% faster than int8 on CPU.
- Cut transcription time of a 4-minute meeting by 56% (real-time factor 0.0855 → 0.0378) with batched decoding (8 speech chunks in parallel) with greedy search, at 97% word agreement with sequential decoding.
- Hybrid retrieval (BM25 + embeddings, RRF) raised MRR from 0.88 to 0.92 (recall@1 75% → 83%).
- Built an eval harness (gold questions, citation checks) comparing a tool-calling agent with one-shot RAG: agent 94% correct, RAG 100%, 94% of agent answers citing the exact source line, at 4.3x the tokens of RAG.

## Whisper accuracy, speed and memory (73 LibriSpeech clips)

| Model | Device | Compute | WER | RTF | × real time | Load (s) | Memory (MB) |
|---|---|---|---|---|---|---|---|
| tiny | cpu | int8 | 10.8% | 0.1228 | 8.1 | 2.083 | 244.7 |
| tiny | cpu | float32 | 11.1% | 0.1611 | 6.2 | 1.641 | 432.4 |
| tiny | cuda | float16 | 11.1% | 0.032 | 31.2 | 1.638 | 576.1 |
| tiny | cuda | int8_float16 | 11.0% | 0.0399 | 25.0 | 1.63 | 561.4 |
| base | cpu | int8 | 9.5% | 0.2433 | 4.1 | 2.117 | 317.1 |
| base | cpu | float32 | 9.3% | 0.3368 | 3.0 | 1.832 | 724.1 |
| base | cuda | float16 | 9.2% | 0.0423 | 23.6 | 1.875 | 574.1 |
| base | cuda | int8_float16 | 8.9% | 0.0501 | 20.0 | 1.643 | 553.9 |
| small | cpu | int8 | 7.0% | 0.7365 | 1.4 | 2.468 | 657.7 |
| small | cpu | float32 | 7.3% | 1.1161 | 0.9 | 3.116 | 2032.9 |
| small | cuda | float16 | 7.3% | 0.0809 | 12.4 | 2.208 | 634.5 |
| small | cuda | int8_float16 | 7.0% | 0.0906 | 11.0 | 2.894 | 702.7 |

## Decoding settings on `resources_RC_Conversation_Sample.mp3` (Whisper base)

| Setting | Audio (s) | Silence removed (s) | Processing (s) | RTF | Time vs baseline | Agreement |
|---|---|---|---|---|---|---|
| Baseline: sequential, no VAD, beam 5 | 238.57 | 0.0 | 20.405 | 0.0855 | +0.0% | 100.0% |
| + Voice activity detection | 238.57 | 5.5 | 20.85 | 0.0874 | +2.2% | 97.2% |
| + Batched x8 | 238.57 | 5.5 | 12.34 | 0.0517 | -39.5% | 97.4% |
| + Batched x8, beam 1 | 238.57 | 5.5 | 9.02 | 0.0378 | -55.8% | 97.4% |
| GPU float16, batched x8 | 238.57 | 5.5 | 2.135 | 0.0089 | -89.5% | 97.4% |

## Retrieval (12 gold questions)

| Retriever | recall@1 | recall@2 | recall@4 | MRR |
|---|---|---|---|---|
| keyword | 75% | 100% | 100% | 0.88 |
| hybrid | 83% | 100% | 100% | 0.92 |

## Agent vs one-shot RAG (groq/openai/gpt-oss-120b)

| Mode | Questions | Correct | Cross-meeting correct | Cites gold line | Grounded | Median latency (s) | Model calls | Tokens |
|---|---|---|---|---|---|---|---|---|
| rag | 16 | 100% | 100% | 94% | 100% | 0.88 | 1 | 741 |
| agent | 16 | 94% | 100% | 94% | 100% | 1.53 | 2.2 | 3151 |

## Local LLM quantization (Qwen/Qwen2.5-1.5B-Instruct-GGUF)

| Quant | File (GB) | Peak memory (MB) | Tokens/s | Accuracy | s/answer |
|---|---|---|---|---|---|
| Q4_K_M | failed: OSError: [WinError -1073741795] Windows Error 0xc000001d | | | | |
| Q8_0 | failed: OSError: [WinError -1073741795] Windows Error 0xc000001d | | | | |
| F16 | failed: OSError: [WinError -1073741795] Windows Error 0xc000001d | | | | |

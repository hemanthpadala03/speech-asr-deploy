# Improvement log (for CV and interviews)

Every change with its measured effect. Measure on the same laptop each time;
`scripts/benchmark_asr.py` appends machine, settings and timings to
`benchmarks/results.csv` and rewrites `benchmarks/RESULTS.md`.

## Baseline (measured 2026-12-03, Hemanth's laptop, CPU)

| Audio | Setup | Audio length | Transcription time | RTF | Speed |
| --- | --- | --- | --- | --- | --- |
| Recorded clip | faster-whisper base, int8, CPU, sequential, no VAD, beam 5 | 3 s | 3.1 s | 0.95 | ~1× real time (includes first-call overhead) |
| RingCentral AI APIs talk | same | 239 s | 23.0 s | 0.10 | ~10× real time |

LLM step (Groq, openai/gpt-oss-120b): 2.9 s for 2,188 input / 887 output tokens on the 239 s talk.

## Change 1: silence skipping, batched decoding, timestamps (2026-12-03)

What changed:
- Voice activity detection (Silero VAD, built into faster-whisper) removes pauses longer than 0.5 s before decoding.
- Optional batched pipeline decodes several speech chunks at once (`ASR_BATCH_SIZE=8`).
- Transcript shown with timestamps; SRT and raw JSON downloads; Performance tab with RTF and silence removed.

Results: run `python scripts/benchmark_asr.py <your audio>` and paste the table from `benchmarks/RESULTS.md` here.

| Config | Time (s) | RTF | × real time | Silence removed | Change vs baseline |
| --- | --- | --- | --- | --- | --- |
| baseline: sequential, no VAD, beam 5 | | | | | 0% |
| sequential + VAD, beam 5 | | | | | |
| batched x8 + VAD, beam 5 | | | | | |
| batched x8 + VAD, beam 1 | | | | | |

CV line (fill in the numbers): "Cut transcription time by X% (RTF A → B) on CPU with VAD-based silence removal and
batched Whisper decoding, with Y% word-level change versus the baseline transcript."

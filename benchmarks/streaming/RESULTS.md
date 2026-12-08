# Streaming ASR benchmark

73 clips (8.02 min), LibriSpeech (hf-internal-testing/librispeech_asr_dummy, clean, 73 clips).
Machine: 12th Gen Intel(R) Core(TM) i5-12450H. Whisper int8 on CPU, greedy (beam 1), word timestamps; LocalAgreement-2, buffer trimmed at 15 s.

| Configuration | WER | Median word lag (s) | p90 word lag (s) | Final transcript after end (s) | RTF |
|---|---|---|---|---|---|
| Whisper base.en offline | 9.3% | - | - | 0.828 | 0.151 |
| Whisper base.en streaming 0.5 s | 11.7% | 11.142 | 24.53 | 12.15 | 3.078 |
| Whisper base.en streaming 1 s | 10.2% | 3.163 | 9.709 | 2.036 | 1.374 |
| Whisper base.en streaming 2 s | 10.6% | 3.658 | 5.635 | 0.924 | 0.548 |
| Whisper small.en offline | 5.7% | - | - | 2.737 | 0.431 |
| Whisper small.en streaming 1 s | 6.7% | 14.478 | 40.337 | 15.724 | 3.899 |
| Emformer RNN-T streaming 0.16 s | 7.5% | 0.25 | 0.273 | 0.174 | 0.575 |

Word lag = time from the end of a word in the audio until it was committed (final), measured in simulated real time. Offline rows have no word lag: the whole clip must be recorded first.

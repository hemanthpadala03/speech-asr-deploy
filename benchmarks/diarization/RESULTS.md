# Speaker diarization benchmark

CPU: 12th Gen Intel(R) Core(TM) i5-12450H, 4 threads, Python 3.11.3, 2026-12-07.

Pipeline: pyannote segmentation-3.0 -> speaker embedding -> clustering (sherpa-onnx, ONNX on CPU).
DER = missed speech + false alarm + speaker confusion, as a share of reference speech; overlapping speech is scored, no forgiveness collar unless stated.

## Synthetic conversations (LibriSpeech test-clean)

40 test conversations (66.4 min, 2-6 speakers, 2% of speech overlapped) from 20 speakers never used for tuning; the clustering threshold and the model were chosen on 16 conversations from the other 20 speakers.

| Embedding model | Threshold (dev) | DER, k given | DER, k estimated | Speaker count right | RTF |
|---|---|---|---|---|---|
| titanet-small (selected) | 0.8 | 12.5% | 12.7% | 98% | 0.139 |
| titanet-large | 0.8 | 12.1% | 12.4% | 92% | 0.311 |
| wespeaker-resnet34 | 0.4 | 15.8% | 17.8% | 65% | 0.278 |
| wespeaker-campplus | 0.4 | 30.9% | 33.4% | 35% | 0.171 |

By number of speakers (titanet-small):

| Speakers | DER, k given | DER, k estimated | Speakers found (mean) | Miss | False alarm | Confusion (k est.) |
|---|---|---|---|---|---|---|
| 2 | 12.7% | 12.7% | 2.0 | 3.5% | 5.6% | 3.6% |
| 3 | 13.4% | 13.4% | 3.0 | 3.4% | 6.8% | 3.1% |
| 4 | 13.4% | 13.4% | 4.0 | 4.4% | 5.8% | 3.2% |
| 5 | 13.0% | 13.0% | 5.0 | 3.8% | 5.8% | 3.4% |
| 6 | 10.7% | 11.7% | 6.2 | 3.3% | 5.3% | 3.1% |

### Overlapping speech (4 speakers, k given)

| Overlapped share of speech | DER | Miss | False alarm | Confusion |
|---|---|---|---|---|
| 0% | 11.6% | 3.6% | 5.2% | 2.8% |
| 6% | 12.3% | 4.1% | 5.3% | 2.9% |
| 9% | 13.4% | 4.4% | 5.4% | 3.6% |
| 13% | 12.6% | 4.7% | 4.8% | 3.0% |

### Background noise (4 speakers)

| SNR | DER, k given | DER, k estimated |
|---|---|---|
| clean | 12.9% | 12.9% |
| 20 dB | 12.5% | 17.1% |
| 10 dB | 12.3% | 12.8% |
| 5 dB | 14.0% | 15.8% |
| 0 dB | 17.1% | 18.5% |

## Who said what: cpWER with Whisper base.en (3 speakers)

| Overlap share | Plain WER (no speakers) | Oracle turns, per segment | Oracle turns, per word | System, per segment | System, per word |
|---|---|---|---|---|---|
| 0% | 3.7% | 3.7% | 4.1% | 12.3% | 13.5% |
| 3% | 7.1% | 7.6% | 10.6% | 14.7% | 19.1% |

## AMI meetings (16 test meetings, 9.1 h, Mix-Headset)

Reference: pyannote/AMI-diarization-setup `only_words`, scored inside the UEM, no collar, overlap scored (the "Full" setup). For scale: pyannote's own speaker-diarization-3.1 pipeline reports 18.8% DER on the full 16-meeting test set in this setup (k estimated).

| Embedding | DER, k given | DER, k given, collar 0.25 s | DER, k estimated | Miss | False alarm | Confusion |
|---|---|---|---|---|---|---|
| titanet-small | 20.9% | 14.4% | 31.0% | 8.9% | 4.3% | 7.7% |

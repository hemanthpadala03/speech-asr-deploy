"""Streaming speech recognition: partial transcripts while audio is still arriving.

Two approaches, compared in scripts/streaming_bench.py:

* ``LocalAgreementStreamer`` turns an offline model (Whisper) into a streaming one.
  Every time new audio arrives it re-decodes a growing buffer and only *commits*
  words that two consecutive hypotheses agree on (LocalAgreement-2, as in
  Machacek et al., "Turning Whisper into Real-Time Transcription System", 2023).
* ``EmformerStreamer`` is a model built for streaming: an Emformer RNN-T that
  reads fixed 160 ms segments and emits tokens immediately (torchaudio).
"""

from asrserve.streaming.words import StreamUpdate, Word

__all__ = ["StreamUpdate", "Word"]

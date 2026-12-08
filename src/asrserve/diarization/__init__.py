"""Speaker diarization: who spoke when.

Pipeline (sherpa-onnx, CPU, no torch):
  1. pyannote segmentation-3.0 (ONNX) finds speech and local speaker changes,
  2. a speaker-embedding model (NeMo TitaNet or WeSpeaker ResNet, ONNX) turns each
     piece into a voice fingerprint,
  3. agglomerative clustering groups the fingerprints into speakers -- either into a
     known number of speakers or by a distance threshold when the number is unknown.

The transcript is then labelled by giving every Whisper segment the speaker it
overlaps most (``assign_speakers``). ``der`` scores the result against reference
labels (diarization error rate).
"""

from asrserve.diarization.assign import assign_speakers, speaker_of, split_by_speaker
from asrserve.diarization.metrics import cpwer, der
from asrserve.diarization.turns import Turn, read_rttm, write_rttm

__all__ = ["Turn", "assign_speakers", "cpwer", "der", "read_rttm", "speaker_of", "split_by_speaker", "write_rttm"]

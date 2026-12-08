"""Synthetic multi-speaker conversations built from single-speaker read speech.

Real meeting corpora with labels (AMI, CHiME-6) are large and licence-bound, so the
controlled test is: take utterances of N different LibriSpeech speakers, lay them out
as alternating turns with natural pauses, and -- the knob that matters -- let a share
of turns start before the previous one ends (overlapping speech). The exact reference
turns and per-speaker transcripts are known, so DER and cpWER can be measured, and the
same conversations can be replayed at different overlap rates, SNRs or speaker counts.

This is the "simulated conversation" recipe used e.g. for LibriCSS / LibriMix-style
evaluation, kept dependency free (numpy only).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from asrserve.diarization.turns import Turn

SR = 16000


@dataclass
class Utterance:
    speaker: str
    audio: np.ndarray  # float32, 16 kHz
    text: str = ""


@dataclass
class Conversation:
    id: str
    audio: np.ndarray
    turns: list[Turn]  # reference speech regions (what DER is scored against)
    texts: list[str]  # transcript per utterance, same order as ``utterances``
    speakers: list[str]
    overlap_ratio: float  # share of speech time with 2+ speakers (measured)
    meta: dict = field(default_factory=dict)
    utterances: list[Turn] = field(default_factory=list)  # one span per placed utterance

    @property
    def duration(self) -> float:
        return self.audio.size / SR

    def speaker_texts(self) -> dict[str, str]:
        out: dict[str, list[str]] = {}
        for t, txt in zip(self.utterances, self.texts, strict=True):
            out.setdefault(t.speaker, []).append(txt)
        return {k: " ".join(v) for k, v in out.items()}


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def speech_regions(audio: np.ndarray, *, floor_db: float = -35.0, min_gap: float = 0.3, frame: int = 400) -> list[tuple[float, float]]:
    """Energy-based speech regions inside one clean utterance (seconds, relative to its start).

    Used for the *reference* labels: LibriSpeech utterances carry leading/trailing silence
    and pauses, and labelling those as speech would charge the diarizer for "missing" them.
    Frames within ``floor_db`` of the utterance's loudest frame count as speech; gaps shorter
    than ``min_gap`` are bridged (a pause inside a sentence is still the same turn).
    """
    n = audio.size // frame
    if n == 0:
        return [(0.0, audio.size / SR)]
    e = 10 * np.log10(np.mean(np.square(audio[: n * frame].reshape(n, frame), dtype=np.float64), axis=1) + 1e-10)
    on = e > e.max() + floor_db
    regions: list[list[float]] = []
    for i in np.flatnonzero(on):
        a, b = i * frame / SR, (i + 1) * frame / SR
        if regions and a - regions[-1][1] < min_gap:
            regions[-1][1] = b
        else:
            regions.append([a, b])
    return [(a, b) for a, b in regions] or [(0.0, audio.size / SR)]


def make_conversation(
    pool: dict[str, list[Utterance]],
    *,
    num_speakers: int,
    num_turns: int,
    overlap_prob: float = 0.0,
    max_overlap_sec: float = 2.0,
    pause_sec: tuple[float, float] = (0.2, 1.0),
    snr_db: float | None = None,
    seed: int = 0,
    conv_id: str = "conv",
) -> Conversation:
    """Turns pick a speaker different from the previous one; each turn uses an unused utterance.

    ``overlap_prob``: chance a turn starts up to ``max_overlap_sec`` before the previous turn
    ends (barge-in). ``snr_db``: add white-ish noise at this SNR relative to speech level.
    """
    rng = random.Random(seed)
    eligible = [s for s, utts in pool.items() if len(utts) >= 2]
    if len(eligible) < num_speakers:
        raise ValueError(f"need {num_speakers} speakers with 2+ utterances, have {len(eligible)}")
    speakers = rng.sample(sorted(eligible), num_speakers)
    queues = {s: rng.sample(pool[s], len(pool[s])) for s in speakers}
    used = {s: 0 for s in speakers}
    pieces: list[tuple[int, Utterance]] = []
    cursor = int(rng.uniform(0.3, 1.0) * SR)
    prev_end, prev_spk = cursor, None
    for i in range(num_turns):
        # everyone speaks at least once in the first num_speakers turns
        if i < num_speakers:
            spk = speakers[i]
        else:
            spk = rng.choice([s for s in speakers if s != prev_spk])
        utt = queues[spk][used[spk] % len(queues[spk])]
        used[spk] += 1
        prev_len = pieces[-1][1].audio.size if pieces else 0
        if pieces and rng.random() < overlap_prob:
            ov = rng.uniform(0.5, max_overlap_sec)
            ov = min(ov, 0.5 * prev_len / SR, 0.5 * utt.audio.size / SR)
            start = prev_end - int(ov * SR)
        else:
            start = prev_end + int(rng.uniform(*pause_sec) * SR) if pieces else cursor
        pieces.append((start, utt))
        prev_end = max(prev_end, start + utt.audio.size)
        prev_spk = spk

    total = prev_end + int(0.5 * SR)
    mix = np.zeros(total, dtype=np.float32)
    level = np.median([_rms(u.audio) for _, u in pieces])
    turns, texts, speech_turns = [], [], []
    for start, u in pieces:
        gain = level / _rms(u.audio)  # every speaker at the same loudness
        mix[start : start + u.audio.size] += (u.audio * gain).astype(np.float32)
        regions = speech_regions(u.audio)
        turns.append(Turn(start / SR + regions[0][0], start / SR + regions[-1][1], u.speaker))
        texts.append(u.text)
        speech_turns += [Turn(start / SR + a, start / SR + b, u.speaker) for a, b in regions]
    if snr_db is not None:
        nrng = np.random.default_rng(seed)
        noise = nrng.standard_normal(total).astype(np.float32)
        # pink-ish: smooth white noise so it is less trivially separable
        noise = np.convolve(noise, np.ones(4, dtype=np.float32) / 4, mode="same")
        noise *= level / _rms(noise) / (10 ** (snr_db / 20))
        mix += noise
    peak = float(np.max(np.abs(mix))) or 1.0
    if peak > 0.99:
        mix *= 0.99 / peak

    # measured overlap share
    act = np.zeros(int(np.ceil(total / 160)) + 1, dtype=np.int16)
    for t in speech_turns:
        act[int(t.start * 100) : int(t.end * 100)] += 1
    speech = int((act > 0).sum())
    overlap = int((act > 1).sum())
    order = sorted(range(len(turns)), key=lambda k: turns[k].start)
    return Conversation(
        id=conv_id,
        audio=mix,
        turns=sorted(speech_turns, key=lambda t: t.start),
        texts=[texts[k] for k in order],
        utterances=[turns[k] for k in order],
        speakers=speakers,
        overlap_ratio=overlap / speech if speech else 0.0,
        meta={"num_speakers": num_speakers, "num_turns": num_turns, "overlap_prob": overlap_prob, "snr_db": snr_db, "seed": seed},
    )

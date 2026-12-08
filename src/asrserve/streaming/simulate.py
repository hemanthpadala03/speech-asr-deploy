"""Replay a recording as if it arrived in real time and measure streaming behaviour.

Chunk ``i`` becomes available at stream time ``(i + 1) * chunk_sec``. Processing
starts when both the chunk has arrived and the previous step has finished, so a
model slower than real time falls behind and its delay grows -- exactly what a
live user would see.

Per committed word we record the emission time (stream clock) and its lag
behind the word's end in the audio. For Whisper the end time comes from its own
word timestamps; for Emformer it is the end of the segment that produced it (an
upper bound on the true word end, so its lags are conservative).
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from asrserve.streaming.words import StreamUpdate

SAMPLE_RATE = 16000


class Streamer(Protocol):
    def insert_audio(self, chunk: np.ndarray) -> None: ...
    def process(self) -> StreamUpdate: ...
    def finish(self) -> StreamUpdate: ...
    @property
    def text(self) -> str: ...


@dataclass
class StreamRun:
    text: str
    duration: float
    compute_sec: float
    word_lags: list[float] = field(default_factory=list)
    first_partial_sec: float | None = None  # stream time when the first partial text appeared
    finalize_lag: float = 0.0  # time after the audio ended until the final transcript was ready
    steps: int = 0

    @property
    def rtf(self) -> float:
        return self.compute_sec / self.duration if self.duration else 0.0


def simulate(streamer: Streamer, audio: np.ndarray, chunk_sec: float, clock=time.perf_counter) -> StreamRun:
    audio = np.asarray(audio, dtype=np.float32)
    duration = audio.size / SAMPLE_RATE
    step = max(int(round(chunk_sec * SAMPLE_RATE)), 1)
    now = 0.0  # simulated stream clock
    compute = 0.0
    lags: list[float] = []
    first_partial = None
    steps = 0
    for i in range(0, audio.size, step):
        arrival = min(i + step, audio.size) / SAMPLE_RATE
        now = max(now, arrival)
        streamer.insert_audio(audio[i : i + step])
        t0 = clock()
        upd = streamer.process()
        dt = clock() - t0
        compute += dt
        now += dt
        steps += 1
        lags += [now - w.end for w in upd.committed]
        if first_partial is None and (upd.committed or upd.partial):
            first_partial = now
    t0 = clock()
    upd = streamer.finish()
    dt = clock() - t0
    compute += dt
    now = max(now, duration) + dt
    lags += [now - w.end for w in upd.committed]
    return StreamRun(
        text=streamer.text,
        duration=duration,
        compute_sec=compute,
        word_lags=[max(lag, 0.0) for lag in lags],
        first_partial_sec=first_partial,
        finalize_lag=now - duration,
        steps=steps,
    )


def summarize_lags(lags: list[float]) -> dict[str, float | None]:
    if not lags:
        return {"mean": None, "median": None, "p90": None}
    s = sorted(lags)
    return {
        "mean": round(statistics.fmean(s), 3),
        "median": round(statistics.median(s), 3),
        "p90": round(s[min(len(s) - 1, int(0.9 * len(s)))], 3),
    }

"""LocalAgreement-n streaming policy for an offline ASR model.

The model is called on an audio *buffer* that grows as chunks arrive. A word is
committed once ``n`` consecutive hypotheses agree on it (same text, as a common
prefix after the already committed words). Committed words are final; the rest
of the latest hypothesis is shown as a partial result.

To keep decoding cost bounded, the buffer is trimmed once it gets longer than
``buffer_trim_sec``: everything up to the end of the last committed word is
dropped, and the committed text is passed to the model as a prompt instead.

The decoder is any callable ``decode(audio: np.ndarray, prompt: str) -> list[Word]``
whose word times are relative to the start of ``audio`` (16 kHz mono float32).
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from asrserve.streaming.words import StreamUpdate, Word

SAMPLE_RATE = 16000

Decoder = Callable[[np.ndarray, str], list[Word]]


def _norm(text: str) -> str:
    return re.sub(r"[^\w']", "", text.lower())


class LocalAgreementStreamer:
    def __init__(
        self,
        decode: Decoder,
        *,
        agreement: int = 2,
        buffer_trim_sec: float = 15.0,
        prompt_chars: int = 200,
    ):
        if agreement < 2:
            raise ValueError("agreement must be at least 2 (1 would commit every guess)")
        self.decode = decode
        self.agreement = agreement
        self.buffer_trim_sec = buffer_trim_sec
        self.prompt_chars = prompt_chars
        self.reset()

    def reset(self) -> None:
        self.audio = np.zeros(0, dtype=np.float32)
        self.buffer_offset = 0.0  # stream time (s) of audio[0]
        self.committed: list[Word] = []  # everything committed so far, stream times
        self._history: list[list[Word]] = []  # last hypotheses (uncommitted part), stream times
        self.decode_calls = 0

    # -- public API ---------------------------------------------------------
    def insert_audio(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        self.audio = np.concatenate([self.audio, chunk])

    def process(self) -> StreamUpdate:
        """Decode the buffer once and commit what the last ``agreement`` hypotheses share."""
        if self.audio.size == 0:
            return StreamUpdate()
        hyp = self._decode_buffer()
        self._history.append(hyp)
        self._history = self._history[-self.agreement :]
        new = self._agreed_prefix() if len(self._history) == self.agreement else []
        if new:
            self.committed.extend(new)
            self._history = [h[len(new) :] for h in self._history]
        partial = self._history[-1] if self._history else []
        self._maybe_trim()
        return StreamUpdate(committed=new, partial=list(partial))

    def finish(self) -> StreamUpdate:
        """End of stream: commit the latest hypothesis as it is."""
        rest = self._history[-1] if self._history else (self._decode_buffer() if self.audio.size else [])
        self.committed.extend(rest)
        self._history = []
        return StreamUpdate(committed=list(rest), partial=[])

    @property
    def text(self) -> str:
        return " ".join(w.text.strip() for w in self.committed if w.text.strip())

    # -- internals ------------------------------------------------------------
    def _prompt(self) -> str:
        # Committed words that are no longer inside the buffer give the model context.
        before = [w.text.strip() for w in self.committed if w.end <= self.buffer_offset + 1e-6]
        return " ".join(before)[-self.prompt_chars :]

    def _decode_buffer(self) -> list[Word]:
        self.decode_calls += 1
        words = self.decode(self.audio, self._prompt())
        out = [Word(w.start + self.buffer_offset, w.end + self.buffer_offset, w.text) for w in words if w.text.strip()]
        # Drop what was already committed: words ending before the last committed end,
        # then any leading words that repeat the tail of the committed text (n-gram overlap).
        last_end = self.committed[-1].end if self.committed else 0.0
        out = [w for w in out if w.end > last_end - 0.1]
        return self._drop_repeated_head(out)

    def _drop_repeated_head(self, words: list[Word]) -> list[Word]:
        if not self.committed or not words:
            return words
        tail = [_norm(w.text) for w in self.committed[-5:]]
        for n in range(min(5, len(words), len(tail)), 0, -1):
            if tail[-n:] == [_norm(w.text) for w in words[:n]]:
                return words[n:]
        return words

    def _agreed_prefix(self) -> list[Word]:
        first, *others = self._history
        agreed: list[Word] = []
        for i, w in enumerate(first):
            if all(len(h) > i and _norm(h[i].text) == _norm(w.text) for h in others):
                agreed.append(self._history[-1][i])  # keep the newest timing
            else:
                break
        return agreed

    def _maybe_trim(self) -> None:
        length = self.audio.size / SAMPLE_RATE
        if length <= self.buffer_trim_sec or not self.committed:
            return
        cut_time = self.committed[-1].end
        cut = int(round((cut_time - self.buffer_offset) * SAMPLE_RATE))
        if 0 < cut < self.audio.size:
            self.audio = self.audio[cut:]
            self.buffer_offset = cut_time
            self._history = [[w for w in h if w.start >= cut_time - 0.05] for h in self._history]

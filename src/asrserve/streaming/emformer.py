"""A natively streaming model: torchaudio's Emformer RNN-T trained on LibriSpeech.

It reads audio in fixed segments (160 ms plus 40 ms look-ahead) and emits
SentencePiece tokens as soon as each segment is decoded, carrying its state
forward. Needs ``torch`` and ``torchaudio`` (pinned to 2.5.x in the benchmark
launcher); the weights download on first use.
"""

from __future__ import annotations

import numpy as np

from asrserve.streaming.words import StreamUpdate, Word


class EmformerStreamer:
    def __init__(self, beam_width: int = 10):
        import torch
        from torchaudio.pipelines import EMFORMER_RNNT_BASE_LIBRISPEECH as bundle

        self.torch = torch
        self.bundle = bundle
        self.feature_extractor = bundle.get_streaming_feature_extractor()
        self.decoder = bundle.get_decoder()
        self.token_processor = bundle.get_token_processor()
        self.beam_width = beam_width
        self.segment = bundle.segment_length * bundle.hop_length  # samples per step (2560 = 160 ms)
        self.context = bundle.right_context_length * bundle.hop_length  # look-ahead samples (640 = 40 ms)
        self.frame_sec = bundle.hop_length * 4 / bundle.sample_rate  # one encoder frame after 4x subsampling
        self.reset()

    @property
    def chunk_sec(self) -> float:
        return self.segment / 16000

    def reset(self) -> None:
        self.pending = np.zeros(0, dtype=np.float32)
        self.state = None
        self.hypothesis = None
        self.text_so_far = ""
        self.committed: list[Word] = []
        self.samples_done = 0
        self.decode_calls = 0

    def insert_audio(self, chunk: np.ndarray) -> None:
        self.pending = np.concatenate([self.pending, np.asarray(chunk, dtype=np.float32).reshape(-1)])

    def _step(self, segment: np.ndarray) -> list[Word]:
        torch = self.torch
        with torch.inference_mode():
            features, length = self.feature_extractor(torch.from_numpy(segment))
            hyps, self.state = self.decoder.infer(features, length, self.beam_width, state=self.state, hypothesis=self.hypothesis)
        self.decode_calls += 1
        self.hypothesis = hyps
        text = self.token_processor(hyps[0][0], lstrip=False)
        self.samples_done += self.segment
        now = self.samples_done / 16000
        new_words: list[Word] = []
        # Words are complete once a space follows them; the last word stays open.
        full = text.strip()
        done = full.split(" ")[:-1] if full and not text.endswith(" ") else full.split(" ")
        prev = self.text_so_far.split()
        for w in done[len(prev):]:
            if w:
                new_words.append(Word(max(now - self.chunk_sec, 0.0), now, w))
        if new_words:
            self.text_so_far = " ".join(prev + [w.text for w in new_words])
        self._last_text = full
        return new_words

    def process(self) -> StreamUpdate:
        new: list[Word] = []
        need = self.segment + self.context
        while self.pending.size >= need:
            seg = self.pending[:need]
            self.pending = self.pending[self.segment :]
            new.extend(self._step(seg))
        self.committed.extend(new)
        partial_word = getattr(self, "_last_text", "").split()[len(self.text_so_far.split()):]
        partial = [Word(self.samples_done / 16000, self.samples_done / 16000, w) for w in partial_word]
        return StreamUpdate(committed=new, partial=partial)

    def finish(self) -> StreamUpdate:
        need = self.segment + self.context
        if self.pending.size:
            self.pending = np.concatenate([self.pending, np.zeros(max(need - self.pending.size, 0), dtype=np.float32)])
        upd = self.process()
        rest = getattr(self, "_last_text", "").split()[len(self.text_so_far.split()):]
        end = self.samples_done / 16000
        tail = [Word(end, end, w) for w in rest]
        self.committed.extend(tail)
        self.text_so_far = " ".join(self.text_so_far.split() + rest)
        return StreamUpdate(committed=upd.committed + tail, partial=[])

    @property
    def text(self) -> str:
        # The final best hypothesis. Beam search can still revise early tokens, so this
        # may differ slightly from the words committed along the way; WER uses this.
        return getattr(self, "_last_text", "").strip() or " ".join(w.text for w in self.committed)

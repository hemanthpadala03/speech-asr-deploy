"""Streaming policy and simulator, with a fake decoder (no model download)."""

import numpy as np
import pytest

from asrserve.streaming.local_agreement import LocalAgreementStreamer
from asrserve.streaming.simulate import simulate, summarize_lags
from asrserve.streaming.words import Word

SR = 16000
REF = [Word(0.2, 0.6, " the"), Word(0.6, 1.1, " quick"), Word(1.1, 1.6, " brown"), Word(1.6, 2.2, " fox"),
       Word(2.4, 2.9, " jumps"), Word(2.9, 3.3, " over"), Word(3.3, 3.6, " the"), Word(3.6, 4.2, " lazy"), Word(4.2, 4.8, " dog")]


class FakeDecoder:
    """Knows the true words; returns those that ended inside the buffer.

    The last word that is still being spoken comes out wrong ("uh"), like a real
    model guessing at a cut-off word, so it must never get committed.
    """

    def __init__(self, words=REF):
        self.words = words
        self.offset = 0.0  # set by the test via the streamer's buffer_offset
        self.calls = 0
        self.prompts = []

    def __call__(self, audio, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        end = self.streamer.buffer_offset + audio.size / SR
        out = []
        for w in self.words:
            if w.start < self.streamer.buffer_offset - 1e-6:
                continue
            if w.end <= end:
                out.append(Word(w.start - self.streamer.buffer_offset, w.end - self.streamer.buffer_offset, w.text))
            elif w.start < end:
                out.append(Word(w.start - self.streamer.buffer_offset, end - self.streamer.buffer_offset, " uh"))
                break
        return out


def make(**kw):
    dec = FakeDecoder()
    s = LocalAgreementStreamer(dec, **kw)
    dec.streamer = s
    return s, dec


def test_final_text_matches_reference_and_guesses_are_not_committed():
    s, _ = make()
    audio = np.zeros(int(5.0 * SR), dtype=np.float32)
    committed = []
    for i in range(0, audio.size, SR // 2):
        s.insert_audio(audio[i : i + SR // 2])
        committed += [w.text.strip() for w in s.process().committed]
    assert "uh" not in committed
    s.finish()
    assert s.text == "the quick brown fox jumps over the lazy dog"


def test_words_commit_only_after_two_agreeing_hypotheses():
    s, _ = make()
    s.insert_audio(np.zeros(int(1.2 * SR), dtype=np.float32))
    assert s.process().committed == []  # first hypothesis: nothing to agree with yet
    s.insert_audio(np.zeros(int(0.6 * SR), dtype=np.float32))
    upd = s.process()
    assert [w.text.strip() for w in upd.committed] == ["the", "quick"]
    assert upd.partial_text  # the rest is shown as partial


def test_buffer_is_trimmed_and_prompted_with_committed_text():
    s, dec = make(buffer_trim_sec=2.0)
    audio = np.zeros(int(5.0 * SR), dtype=np.float32)
    for i in range(0, audio.size, SR // 2):
        s.insert_audio(audio[i : i + SR // 2])
        s.process()
    assert s.buffer_offset > 0  # old audio was dropped
    assert s.audio.size / SR < 5.0
    assert any(p for p in dec.prompts)  # committed words were passed on as context
    s.finish()
    assert s.text == "the quick brown fox jumps over the lazy dog"


def test_agreement_must_be_at_least_two():
    with pytest.raises(ValueError):
        LocalAgreementStreamer(lambda a, p: [], agreement=1)


def test_simulate_measures_lag_and_real_time_factor():
    s, _ = make()
    ticks = iter(range(10_000))
    run = simulate(s, np.zeros(int(5.0 * SR), dtype=np.float32), chunk_sec=0.5, clock=lambda: next(ticks) * 0.01)
    assert run.text == "the quick brown fox jumps over the lazy dog"
    assert run.steps == 10
    assert run.word_lags and min(run.word_lags) >= 0
    assert 0 < run.rtf < 1
    stats = summarize_lags(run.word_lags)
    assert stats["median"] is not None and stats["p90"] >= stats["median"]


def test_slow_model_falls_behind():
    fast, _ = make()
    slow, _ = make()
    audio = np.zeros(int(5.0 * SR), dtype=np.float32)
    t1 = iter(range(10_000)); t2 = iter(range(10_000))
    a = simulate(fast, audio, 0.5, clock=lambda: next(t1) * 0.05)  # 0.05 s per decode
    b = simulate(slow, audio, 0.5, clock=lambda: next(t2) * 0.8)  # 0.8 s per decode > 0.5 s chunks
    assert b.rtf > 1 > a.rtf
    assert summarize_lags(b.word_lags)["median"] > summarize_lags(a.word_lags)["median"]

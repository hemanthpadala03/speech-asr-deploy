import numpy as np
import pytest

from asrserve.diarization import (
    Turn,
    assign_speakers,
    cpwer,
    der,
    read_rttm,
    split_by_speaker,
    write_rttm,
)
from asrserve.diarization.synth import SR, Utterance, make_conversation, speech_regions


class Seg:
    def __init__(self, start, end):
        self.start, self.end = start, end


REF = [Turn(0, 4, "A"), Turn(4, 8, "B"), Turn(8, 10, "A")]


def test_der_perfect_and_label_permutation():
    assert der(REF, REF)["der"] == pytest.approx(0.0)
    renamed = [Turn(t.start, t.end, {"A": "x", "B": "y"}[t.speaker]) for t in REF]
    assert der(REF, renamed)["der"] == pytest.approx(0.0)


def test_der_components():
    hyp = [Turn(0, 4, "x"), Turn(4, 6, "y")]  # misses 6-10
    m = der(REF, hyp)
    assert m["miss"] == pytest.approx(0.4, abs=0.01)
    assert m["false_alarm"] == pytest.approx(0.0)
    assert m["confusion"] == pytest.approx(0.0)
    hyp = [Turn(0, 10, "x")]  # one speaker for everything: 4 s confused
    m = der(REF, hyp)
    assert m["confusion"] == pytest.approx(0.4, abs=0.01)
    hyp = [*REF, Turn(10, 12, "A")]
    assert der(REF, hyp)["false_alarm"] == pytest.approx(0.2, abs=0.01)


def test_der_overlap_counts_each_speaker():
    ref = [Turn(0, 4, "A"), Turn(2, 6, "B")]  # 8 s of speaker time
    hyp = [Turn(0, 4, "a"), Turn(4, 6, "b")]  # misses B during the overlap
    assert der(ref, hyp)["miss"] == pytest.approx(2 / 8, abs=0.01)


def test_der_uem_and_collar():
    hyp = [Turn(0, 4, "x"), Turn(4, 10, "y")]
    assert der(REF, hyp, uem=(0, 8))["der"] == pytest.approx(0.0)
    shifted = [Turn(0, 4.2, "x"), Turn(4.2, 8, "y"), Turn(8, 10, "x")]
    assert der(REF, shifted)["der"] > 0
    assert der(REF, shifted, collar=0.25)["der"] == pytest.approx(0.0)


def test_rttm_roundtrip(tmp_path):
    p = tmp_path / "x.rttm"
    p.write_text(write_rttm(REF, "f1"))
    assert read_rttm(p) == REF


def test_assign_speakers_names_in_order():
    segs = [Seg(0.5, 3.5), Seg(4.2, 7), Seg(8.5, 9.5)]
    assert assign_speakers(segs, REF) == ["Speaker 1", "Speaker 2", "Speaker 1"]


def test_split_by_speaker_cuts_inside_a_segment():
    words = [(3.0, 3.5, " so"), (3.5, 3.9, " yes"), (4.1, 4.5, " right"), (4.5, 5.0, " okay")]
    out = split_by_speaker(words, REF)
    assert [(s, t) for s, _, _, t in out] == [("A", "so yes"), ("B", "right okay")]


def test_cpwer_mapping_and_wrong_attribution():
    ref = {"A": "hello there", "B": "good morning"}
    assert cpwer(ref, {"x": "good morning", "y": "hello there"})["cpwer"] == 0.0
    # all words given to one speaker: B's two words are deleted and inserted elsewhere
    m = cpwer(ref, {"x": "hello there good morning"})
    assert m["errors"] == 4
    assert m["cpwer"] == 1.0


def _tone(freq, sec):
    t = np.arange(int(sec * SR)) / SR
    return (0.1 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_speech_regions_trims_silence():
    a = np.concatenate([np.zeros(SR // 2, np.float32), _tone(200, 1.0), np.zeros(SR // 2, np.float32)])
    (start, end), = speech_regions(a)
    assert start == pytest.approx(0.5, abs=0.03)
    assert end == pytest.approx(1.5, abs=0.03)


def test_make_conversation_labels_and_overlap():
    pool = {s: [Utterance(s, _tone(f, 2.0), f"{s} {i}") for i in range(3)] for s, f in [("a", 150), ("b", 250), ("c", 350)]}
    c = make_conversation(pool, num_speakers=3, num_turns=6, overlap_prob=0.0, seed=1)
    assert set(c.speakers) == {"a", "b", "c"}
    assert len(c.utterances) == 6 and c.overlap_ratio == 0.0
    assert all(t2.start >= t1.end for t1, t2 in zip(c.turns, c.turns[1:], strict=False))
    c2 = make_conversation(pool, num_speakers=2, num_turns=8, overlap_prob=1.0, seed=2)
    assert c2.overlap_ratio > 0.1
    assert sum(len(v.split()) for v in c2.speaker_texts().values()) == 16


def test_engine_runs_if_available():
    sherpa = pytest.importorskip("sherpa_onnx")  # noqa: F841
    import os

    models = os.environ.get("DIARIZATION_MODELS")
    if not models:
        pytest.skip("set DIARIZATION_MODELS to a folder with the ONNX models")
    from asrserve.diarization.engine import Diarizer

    d = Diarizer(models)
    pool = {s: [Utterance(s, _tone(f, 2.0)) for _ in range(3)] for s, f in [("a", 150), ("b", 300)]}
    c = make_conversation(pool, num_speakers=2, num_turns=4, seed=0)
    res = d.diarize(c.audio, 2)
    assert res.duration == pytest.approx(c.duration, rel=0.01)


def test_upload_with_speaker_labels(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from asrserve.api.main import app
    from asrserve.api.routes import meetings as meetings_routes
    from asrserve.diarization import service
    from asrserve.diarization.engine import DiarizationResult
    from asrserve.inference.model import TranscriptionResult, TranscriptSegment
    from asrserve.meetings.store import MeetingStore

    store = MeetingStore(tmp_path)
    fake = MagicMock()
    fake.transcribe.return_value = TranscriptionResult(
        text="hello there yes hi", language="en",
        segments=[TranscriptSegment(0.0, 1.4, "hello there", -0.2, 0.01),
                  TranscriptSegment(2.1, 3.4, "yes hi", -0.2, 0.01)],
        duration=4.0, duration_after_vad=4.0, asr_seconds=0.4, options={"model": "base"},
    )
    turns = [Turn(0.0, 1.5, "spk3"), Turn(2.0, 3.5, "spk0")]
    calls = []
    monkeypatch.setattr(service, "available", lambda: True)
    monkeypatch.setattr(service, "diarize_file", lambda path, n: calls.append(n) or DiarizationResult(turns, 0.2, 4.0, 2))
    app.dependency_overrides[meetings_routes._store] = lambda: store
    app.dependency_overrides[meetings_routes._asr_loader] = lambda: (lambda size: fake)
    try:
        c = TestClient(app)
        assert c.get("/api/info").json()["diarization"]["available"] is True
        body = c.post("/api/meetings", files={"file": ("call.wav", b"RIFF", "audio/wav")},
                      data={"model": "tiny", "speakers": "0"}).json()
        plain = c.post("/api/meetings", files={"file": ("call.wav", b"RIFF", "audio/wav")}, data={"model": "tiny"}).json()
    finally:
        app.dependency_overrides.clear()
    assert calls == [0]
    assert [(s["speaker"], s["text"]) for s in body["segments"]] == [("Speaker 1", "hello there"), ("Speaker 2", "yes hi")]
    assert body["speakers"] == ["Speaker 1", "Speaker 2"]
    assert body["performance"]["diarization"]["speakers_found"] == 2
    assert plain["segments"][0]["speaker"] is None and "diarization" not in plain["performance"]


def test_speaker_stats_and_agent_tool():
    from asrserve.agents.meeting_agent import AgentContext, run_tool
    from asrserve.meetings.models import Meeting, Segment

    m = Meeting(id="m1", title="t", source="upload", segments=[
        Segment(0, 0.0, 10.0, "a b c", "Speaker 1"),
        Segment(1, 10.0, 15.0, "d e", "Speaker 2"),
        Segment(2, 15.0, 20.0, "f", "Speaker 1"),
    ])
    stats = m.speaker_stats()
    assert [(v["speaker"], v["seconds"], v["turns"], v["words"]) for v in stats] == [("Speaker 1", 15.0, 2, 4), ("Speaker 2", 5.0, 1, 2)]
    assert stats[0]["share"] == 0.75
    assert Meeting.from_dict(m.to_dict()).speaker_stats() == stats
    ctx = AgentContext(meeting=m, get_summary=lambda _: "", get_action_items=lambda _: [], save_draft=lambda _: None)
    result, preview = run_tool("get_speaker_stats", {}, ctx)
    assert preview == "2 speakers" and result["speakers"][1]["first"] == "[00:10]"

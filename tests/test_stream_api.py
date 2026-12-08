
import numpy as np
from fastapi.testclient import TestClient

from asrserve.api.main import app
from asrserve.api.routes import stream as stream_route
from asrserve.streaming.local_agreement import LocalAgreementStreamer
from asrserve.streaming.words import Word

WORDS = ["live", "captions", "appear", "while", "you", "speak"]


def fake_streamer():
    def decode(audio, prompt):
        n = int(audio.size / 16000 / 0.5)  # one word per half second of audio
        return [Word(i * 0.5, i * 0.5 + 0.4, WORDS[i % len(WORDS)]) for i in range(n)]

    return LocalAgreementStreamer(decode)


def test_websocket_streams_updates_and_final_text(monkeypatch):
    from asrserve.config import get_settings

    monkeypatch.setattr(stream_route, "make_streamer", fake_streamer)
    monkeypatch.setattr(get_settings(), "stream_chunk_sec", 1.0)
    client = TestClient(app)
    pcm = (np.zeros(16000, dtype=np.int16)).tobytes()  # 1 s of silence per frame
    with client.websocket_connect("/ws/stream") as ws:
        assert ws.receive_json()["type"] == "ready"
        updates = []
        for _ in range(3):
            ws.send_bytes(pcm)
            updates.append(ws.receive_json())
        assert all(u["type"] == "update" for u in updates)
        assert any(u["committed"] for u in updates)
        ws.send_text("end")
        final = ws.receive_json()
    assert final["type"] == "final"
    assert final["text"] == "live captions appear while you speak"
    assert final["audio_sec"] == 3.0


def test_second_session_is_turned_away(monkeypatch):
    monkeypatch.setattr(stream_route, "make_streamer", fake_streamer)
    monkeypatch.setattr(stream_route, "_sessions", 1)
    client = TestClient(app)
    with client.websocket_connect("/ws/stream") as ws:
        msg = ws.receive_json()
    assert msg["type"] == "error" and "try again" in msg["detail"]
    stream_route._sessions = 0


def test_stream_info():
    r = TestClient(app).get("/api/stream/info")
    assert r.status_code == 200 and r.json()["policy"] == "LocalAgreement-2"

"""Live transcription over a WebSocket.

Protocol (browser -> server): binary frames of 16 kHz mono 16-bit PCM, then the
text frame ``end``. Server -> browser: JSON messages

    {"type": "ready", "chunk_sec": 1.0, "max_seconds": 60}
    {"type": "update", "committed": "new final words", "partial": "current guess", "audio_sec": 4.0, "decode_ms": 310}
    {"type": "final", "text": "whole transcript", "audio_sec": 12.3, "decode_calls": 13}
    {"type": "error", "detail": "..."}

Decoding uses Whisper with the LocalAgreement-2 policy (asrserve.streaming).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from asrserve.config import get_settings
from asrserve.streaming.local_agreement import LocalAgreementStreamer

log = logging.getLogger(__name__)
router = APIRouter()

_sessions = 0
_lock = asyncio.Lock()


def make_streamer() -> LocalAgreementStreamer:
    """Whisper (the model the server already has loaded) behind LocalAgreement-2. Replaced in tests."""
    from asrserve.inference.model import get_asr_model
    from asrserve.streaming.whisper_backend import WhisperWordDecoder

    s = get_settings()
    asr = get_asr_model(s.stream_model_size or s.asr_model_size)
    return LocalAgreementStreamer(WhisperWordDecoder(asr._model, beam_size=1), buffer_trim_sec=10.0)


@router.get("/api/stream/info")
def stream_info() -> dict:
    s = get_settings()
    return {
        "enabled": s.stream_enabled,
        "chunk_sec": s.stream_chunk_sec,
        "max_seconds": s.stream_max_seconds,
        "model": s.stream_model_size or s.asr_model_size,
        "policy": "LocalAgreement-2",
    }


@router.websocket("/ws/stream")
async def stream(ws: WebSocket) -> None:
    global _sessions
    s = get_settings()
    await ws.accept()
    if not s.stream_enabled:
        await ws.send_json({"type": "error", "detail": "Live transcription is turned off on this server."})
        await ws.close()
        return
    async with _lock:
        if _sessions >= s.stream_max_sessions:
            busy = True
        else:
            busy = False
            _sessions += 1
    if busy:
        await ws.send_json({"type": "error", "detail": "Someone else is using live transcription right now. Please try again in a minute."})
        await ws.close()
        return

    try:
        streamer = await asyncio.to_thread(make_streamer)
        await ws.send_json({"type": "ready", "chunk_sec": s.stream_chunk_sec, "max_seconds": s.stream_max_seconds})
        received = 0  # samples
        pending = 0  # samples since the last decode
        step = int(s.stream_chunk_sec * 16000)
        limit = int(s.stream_max_seconds * 16000)
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                return
            if msg.get("bytes"):
                pcm = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                pcm = pcm[: max(limit - received, 0)]
                streamer.insert_audio(pcm)
                received += pcm.size
                pending += pcm.size
                if pending >= step:
                    pending = 0
                    t0 = time.perf_counter()
                    upd = await asyncio.to_thread(streamer.process)
                    await ws.send_json({
                        "type": "update",
                        "committed": upd.committed_text,
                        "partial": upd.partial_text,
                        "audio_sec": round(received / 16000, 2),
                        "decode_ms": round((time.perf_counter() - t0) * 1000),
                    })
                if received >= limit:
                    break
            elif (msg.get("text") or "").strip() == "end":
                break
        upd = await asyncio.to_thread(streamer.finish)
        await ws.send_json({
            "type": "final",
            "committed": upd.committed_text,
            "text": streamer.text,
            "audio_sec": round(received / 16000, 2),
            "decode_calls": streamer.decode_calls,
            "limit_reached": received >= limit,
        })
        await ws.close()
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # report to the client, do not crash the server
        log.exception("streaming session failed")
        with contextlib.suppress(Exception):
            await ws.send_json({"type": "error", "detail": f"Streaming failed: {exc}"})
            await ws.close()
    finally:
        async with _lock:
            _sessions -= 1

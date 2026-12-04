import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from asrserve.api.middleware import request_context_middleware
from asrserve.api.routes import agent, health, meetings, transcribe
from asrserve.meetings.retrieval import warm_embedder_in_background
from asrserve.monitoring.metrics import instrument

logging.basicConfig(level=logging.INFO)



@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    warm_embedder_in_background()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="asrserve",
    description="Voice intelligence platform: ASR transcription + LLM agent layer",
    version="0.1.0",
)

app.middleware("http")(request_context_middleware)
instrument(app)

app.include_router(health.router, tags=["health"])
app.include_router(transcribe.router, tags=["transcribe"])
app.include_router(agent.router, tags=["agent"])
app.include_router(meetings.router, tags=["meetings"])

# Web UI: a static single-page app (no build step) that talks to /api/*.
_WEB = Path(__file__).resolve().parent.parent / "web" / "static"
app.mount("/static", StaticFiles(directory=_WEB), name="static")


@app.get("/", include_in_schema=False)
def web_ui() -> FileResponse:
    return FileResponse(_WEB / "index.html")

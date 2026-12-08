import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from asrserve.api.middleware import request_context_middleware
from asrserve.api.routes import agent, health, meetings, stream, transcribe
from asrserve.meetings.retrieval import warm_embedder_in_background
from asrserve.monitoring.metrics import instrument

logging.basicConfig(level=logging.INFO)



def _mcp_endpoint() -> tuple[Any, Any]:
    """The meeting tools as a remote MCP server (streamable HTTP), if the `mcp` package is installed."""
    try:
        from asrserve.mcp_server import mcp
    except ImportError:
        return None, None
    sub = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,  # no per-client session state: fine on scale-to-zero Cloud Run
        json_response=True,
        host="0.0.0.0",  # public service: no localhost-only Host check
    )
    route = next(r for r in sub.routes if getattr(r, "path", None) == "/mcp")
    return mcp, route


_mcp, _mcp_route = _mcp_endpoint()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    warm_embedder_in_background()
    if _mcp is None:
        yield
        return
    async with _mcp.session_manager.run():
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
app.include_router(stream.router, tags=["stream"])
if _mcp_route is not None:
    app.router.routes.append(_mcp_route)  # POST /mcp: MCP clients (Claude Desktop, Cursor, ...)

# Web UI: a static single-page app (no build step) that talks to /api/*.
_WEB = Path(__file__).resolve().parent.parent / "web" / "static"
app.mount("/static", StaticFiles(directory=_WEB), name="static")


@app.get("/", include_in_schema=False)
def web_ui() -> FileResponse:
    return FileResponse(_WEB / "index.html")

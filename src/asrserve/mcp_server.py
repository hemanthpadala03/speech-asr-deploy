"""MCP server: the meeting tools, for any MCP client (Claude Desktop, Cursor, VS Code...).

The web app's agent and this server share the same tool code (`agents.meeting_agent.run_tool`)
and the same hybrid search. The difference is who runs the reasoning loop: on the website it
is gpt-oss on Groq; over MCP it is the client's own model, and this server only executes tools.

All tools are read-only. Answers carry the same citations as the web app: `[M2 01:22]` means
meeting M2 at 1 min 22 s, with M1 the oldest meeting.

Two ways to run it:
- locally over stdio (Claude Desktop starts it):  `python -m asrserve.mcp_server`
- remotely over streamable HTTP, mounted at `/mcp` on the FastAPI app (see api/main.py).
  The workspace comes from the `X-Workspace` header or `?ws=` in the URL, as in the web app.
"""

from __future__ import annotations

import os
from typing import Any

from mcp.server.mcpserver import Context, MCPServer

from asrserve.agents.meeting_agent import AgentContext, run_tool
from asrserve.meetings.models import Meeting, format_clock
from asrserve.meetings.store import (
    SAMPLES,
    MeetingStore,
    get_store,
    meeting_refs,
    normalize_workspace,
)

INSTRUCTIONS = """\
Tools over a user's meeting transcripts (transcribed with Whisper).
Meetings are named M1, M2, ... with M1 the oldest; 'latest' is the newest meeting.
Start with list_meetings. Use search_meetings to find where something was said, then
read_transcript to read around a hit. For "did X do what they promised?", compare
get_action_items(meeting="previous") with a search of the latest meeting.
Cite like the transcript lines do: [M2 01:22]. Speakers are not identified (no diarization).
"""

mcp = MCPServer(name="asrserve-meetings", title="asrserve: meeting transcripts", instructions=INSTRUCTIONS)

# Remote use is public, so summaries and action items that would need an LLM call are only
# served when already generated in the web app. Locally (your own key) they are generated.
ALLOW_LLM = os.environ.get("ASRSERVE_MCP_ALLOW_LLM", "1") not in {"0", "false", "no"}


def _request(ctx: Context | None) -> Any:
    """The HTTP request behind a remote call; None over stdio or outside a request."""
    if ctx is None:
        return None
    try:
        return getattr(ctx.request_context, "request", None)
    except ValueError:
        return None


def _workspace(ctx: Context | None) -> str:
    req = _request(ctx)
    ws = None
    if req is not None:
        headers = getattr(req, "headers", None) or {}
        ws = headers.get("x-workspace") or getattr(req, "query_params", {}).get("ws")
    return normalize_workspace(ws or os.environ.get("ASRSERVE_MCP_WORKSPACE"))


def _store(ctx: Context | None) -> MeetingStore:
    store = get_store(_workspace(ctx))
    if not any(store.root.glob("*.json")):  # empty workspace: start with the sample series
        for sample_id in SAMPLES:
            store.get(sample_id)
    return store


def _llm_text(kind: str, meeting: Meeting, store: MeetingStore) -> Any:
    cached = meeting.summary if kind == "summary" else meeting.action_items
    if cached is not None or not ALLOW_LLM:
        return cached
    from asrserve.api.deps import get_case_team_copilot
    from asrserve.meetings.service import ensure_action_items, ensure_summary

    fn = ensure_summary if kind == "summary" else ensure_action_items
    return fn(meeting, get_case_team_copilot(), store)[0]


def _agent_context(store: MeetingStore) -> AgentContext:
    meetings = store.list()
    if not meetings:
        raise ValueError("this workspace has no meetings yet")
    latest = meetings[0]  # list() is newest first

    def summary(m: Meeting) -> str:
        text = _llm_text("summary", m, store)
        return text if text is not None else "(no summary generated yet: open the meeting in the web app and click Summary)"

    def action_items(m: Meeting) -> list[dict[str, Any]]:
        items = _llm_text("action_items", m, store)
        return items if items is not None else []

    def no_drafts(_: dict[str, Any]) -> None:
        raise ValueError("this MCP server is read-only")

    return _McpContext(meeting=latest, get_summary=summary, get_action_items=action_items,
                       save_draft=no_drafts, all_meetings=lambda: meetings)


class _McpContext(AgentContext):
    """Over MCP there is no "current meeting" on screen, so every citation names its meeting."""

    def prefix(self, meeting: Meeting) -> str:
        return f"{self.ref_of(meeting)} "


def _scope(meeting: str | None) -> str:
    value = (meeting or "latest").strip()
    return "current" if value.lower() in {"latest", "newest", "last", "current"} else value


def _run(name: str, args: dict[str, Any], ctx: Context | None) -> dict[str, Any]:
    req = _request(ctx)
    if req is not None:  # remote call: per-IP hourly limit, like the web app's
        from fastapi import HTTPException

        from asrserve.api.ratelimit import client_ip, mcp_calls

        try:
            mcp_calls.check(client_ip(req), limit=int(os.environ.get("MCP_CALLS_PER_HOUR", "300")))
        except HTTPException as exc:
            raise ValueError(exc.detail) from None
    result, _preview = run_tool(name, args, _agent_context(_store(ctx)))
    return result


@mcp.tool(title="List meetings")
def list_meetings(ctx: Context | None = None) -> dict[str, Any]:
    """List the meetings in this workspace, oldest first, with their M1/M2... names."""
    store = _store(ctx)
    refs = meeting_refs(store.list())
    rows = []
    for ref, m in refs.items():
        rows.append({
            "ref": ref,
            "title": m.title,
            "date": m.created_at[:10],
            "duration": format_clock(m.duration or (m.segments[-1].end if m.segments else 0)),
            "segments": len(m.segments),
            "has_summary": m.summary is not None,
            "action_items": None if m.action_items is None else len(m.action_items),
        })
    return {"meetings": rows, "latest": rows[-1]["ref"] if rows else None}


@mcp.tool(title="Search meetings")
def search_meetings(query: str, meeting: str = "all", k: int = 4, ctx: Context | None = None) -> dict[str, Any]:
    """Hybrid search (BM25 + embeddings) over transcripts.

    meeting: "all" (default) searches every meeting; "latest", "M1", "M2"... searches one.
    Returns passages with timestamped lines to cite, e.g. [M1 02:14].
    """
    scope = "all" if (meeting or "all").lower() == "all" else _scope(meeting)
    return _run("search_transcript", {"query": query, "meeting": scope, "k": k}, ctx)


@mcp.tool(title="Read transcript")
def read_transcript(meeting: str = "latest", start: str = "00:00", end: str = "", ctx: Context | None = None) -> dict[str, Any]:
    """Read the transcript lines of one meeting between two times (mm:ss), up to 3 minutes at once."""
    if not end:
        mins, secs = (start.split(":") + ["0"])[:2]
        end = format_clock(int(mins) * 60 + int(secs) + 120)
    return _run("read_transcript", {"meeting": _scope(meeting), "start": start, "end": end}, ctx)


@mcp.tool(title="Get action items")
def get_action_items(meeting: str = "latest", ctx: Context | None = None) -> dict[str, Any]:
    """Action items (task, owner, due date, timestamp) of a meeting.

    meeting: "latest", "previous" (every meeting before the latest), or "M1", "M2"...
    """
    scope = "previous" if (meeting or "").lower() in {"previous", "earlier"} else _scope(meeting)
    result = _run("get_action_items", {"meeting": scope}, ctx)
    if not result.get("action_items") and "note" not in result:
        result["note"] = ("No stored action items: they haven't been extracted for this meeting yet (open it in the "
                          "web app and click Action items). Until then, search_meetings for phrases like "
                          "'can you own', 'by Friday' or 'send' finds the commitments.")
    return result


@mcp.tool(title="Get summary")
def get_summary(meeting: str = "latest", ctx: Context | None = None) -> dict[str, Any]:
    """Short summary of a meeting ("latest", "M1", "M2"...)."""
    return _run("get_summary", {"meeting": _scope(meeting)}, ctx)


@mcp.tool(title="Speaker talk time")
def get_speaker_stats(meeting: str = "latest", ctx: Context | None = None) -> dict[str, Any]:
    """Talk time, turns and words per speaker in a meeting with speaker labels ("latest", "M1"...)."""
    return _run("get_speaker_stats", {"meeting": _scope(meeting)}, ctx)


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()

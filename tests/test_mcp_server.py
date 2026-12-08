"""MCP server: the meeting tools over the Model Context Protocol (in-process and over HTTP)."""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("mcp")


@pytest.fixture()
def mcp_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MEETINGS_DIR", str(tmp_path))
    monkeypatch.setenv("USE_EMBEDDINGS", "false")
    from asrserve import config
    from asrserve.meetings import store

    config.get_settings.cache_clear() if hasattr(config.get_settings, "cache_clear") else None
    store.get_store.cache_clear()
    import asrserve.mcp_server as server

    monkeypatch.setattr(server, "ALLOW_LLM", False)
    yield server
    store.get_store.cache_clear()


def _call(server, name, args=None):
    result = asyncio.run(server.mcp.call_tool(name, args or {}))
    return json.loads(result.content[0].text)


def test_tools_are_listed_and_read_only(mcp_env):
    tools = {t.name for t in asyncio.run(mcp_env.mcp.list_tools())}
    assert tools == {"list_meetings", "search_meetings", "read_transcript", "get_action_items", "get_summary", "get_speaker_stats"}


def test_empty_workspace_starts_with_the_sample_series(mcp_env):
    out = _call(mcp_env, "list_meetings")
    assert [m["ref"] for m in out["meetings"]] == ["M1", "M2"]
    assert out["latest"] == "M2"


def test_search_all_meetings_cites_meeting_and_time(mcp_env):
    out = _call(mcp_env, "search_meetings", {"query": "James warehouse cost data Friday", "k": 3})
    lines = [line for p in out["passages"] for line in p["lines"]]
    assert any(line.startswith("[M1 ") and "James" in line for line in lines)


def test_latest_meeting_citations_name_the_meeting_too(mcp_env):
    out = _call(mcp_env, "read_transcript", {"meeting": "latest", "start": "00:00", "end": "00:40"})
    assert out["lines"] and all(line.startswith("[M2 ") for line in out["lines"])


def test_summary_is_not_generated_when_llm_calls_are_off(mcp_env):
    out = _call(mcp_env, "get_summary", {"meeting": "M1"})
    assert "no summary generated yet" in out["summary"]


def test_unknown_meeting_is_a_tool_error(mcp_env):
    with pytest.raises(Exception, match="read_transcript|unknown meeting"):
        _call(mcp_env, "read_transcript", {"meeting": "M9"})


def test_mounted_on_the_api_over_streamable_http(mcp_env):
    from fastapi.testclient import TestClient

    from asrserve.api.main import app

    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}
    with TestClient(app) as client:
        r = client.post("/mcp?ws=test-workspace-1", json=init, headers=headers)
        assert r.status_code == 200, r.text
        assert r.json()["result"]["serverInfo"]["name"] == "asrserve-meetings"
        call = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_meetings", "arguments": {}}}
        r = client.post("/mcp?ws=test-workspace-1", json=call, headers={**headers, "MCP-Protocol-Version": "2025-06-18"})
        assert r.status_code == 200, r.text
        payload = json.loads(r.json()["result"]["content"][0]["text"])
        assert payload["latest"] == "M2"


def test_missing_action_items_are_explained_not_silently_empty(mcp_env):
    out = _call(mcp_env, "get_action_items", {"meeting": "previous"})
    assert out["action_items"] == [] and "haven't been extracted" in out["note"]

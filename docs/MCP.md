# MCP server

The meeting tools are also a [Model Context Protocol](https://modelcontextprotocol.io) server,
so any MCP client can use them: Claude (desktop and web), Cursor, VS Code, and others. Ask
"Did James send the cost data he promised in the kickoff?" in Claude, and Claude calls this
server's tools, then answers with citations like `[M1 01:22]`.

Code: [`src/asrserve/mcp_server.py`](../src/asrserve/mcp_server.py). It uses the official Python
SDK (`mcp` 2.x, `MCPServer`).

## Same tools, two loops

| | Web app agent | MCP |
|---|---|---|
| Who reasons and picks tools | gpt-oss-120b on Groq (`agents/meeting_agent.py`) | the client's own model (Claude, ...) |
| Who runs the tools | this server | this server |
| Tool code | `run_tool()` | the same `run_tool()` |
| Who pays for the model | this project | the client |

The tools are written once and used both ways. The search behind them is the same hybrid
retrieval (BM25 + bge-small embeddings, fused with RRF).

## Tools

All of them are read-only. Meetings are named M1, M2, ... with M1 the oldest; `latest` is the newest.

| Tool | What it returns |
|---|---|
| `list_meetings` | Every meeting with its M-number, title, date, length, and whether a summary and action items exist |
| `search_meetings(query, meeting="all", k=4)` | Hybrid search across all meetings or one. Passages are timestamped lines, ready to cite |
| `read_transcript(meeting, start, end)` | Transcript lines between two times, up to 3 minutes per call |
| `get_action_items(meeting)` | Task, owner, due date and timestamp. `meeting="previous"` returns every meeting before the latest, for "did they do it?" questions |
| `get_summary(meeting)` | Short summary |

Every citation names its meeting (`[M2 01:22]`), because an MCP client has no "current meeting"
on screen.

## Connect

### The deployed site (remote, streamable HTTP)

The home page shows your personal link under **Ask your meetings from Claude Desktop or Cursor**.
It looks like `https://<your-service>.run.app/mcp?ws=<your-workspace-id>`. The `ws` part selects
the meetings of the browser you copied it from. Without it you get the shared sample meetings.

- **Claude** (desktop or web): Settings → Connectors → Add custom connector, then paste the link.
- **Cursor**: Settings → MCP → Add new MCP server, type `streamable-http` (or `url`), then paste the link.
- **VS Code**: Command Palette → "MCP: Add Server" → HTTP, then paste the link.

### Your own machine (local, stdio)

The client starts the server itself and reads the meetings in your local `MEETINGS_DIR`. In
Claude Desktop's `claude_desktop_config.json` (Settings → Developer → Edit config):

```json
{
  "mcpServers": {
    "asrserve": {
      "command": "C:\\Drive_d\\Python\\speech-asr-deploy\\.venv\\Scripts\\asrserve-mcp.exe",
      "env": { "MEETINGS_DIR": "C:\\Drive_d\\Python\\speech-asr-deploy\\data\\meetings" }
    }
  }
}
```

On macOS or Linux, `command` is `/path/to/.venv/bin/asrserve-mcp`. Restart Claude Desktop, and
the tools appear under the tools icon.

To try it without a client, run the MCP Inspector: `npx @modelcontextprotocol/inspector`, choose
STDIO, and enter the command above.

## Safety

- **Read-only.** There are no tools that upload, edit, delete or send anything. Drafting
  follow-up emails stays in the web app.
- **Workspaces.** The link only opens the workspace in its `ws` parameter. Anyone with the link
  can read those meetings, so share it like a document link.
- **Rate limit.** Remote calls are limited per IP (`MCP_CALLS_PER_HOUR`, default 300), like
  the web app's question limit.
- **LLM spend.** Summaries and action items are extracted once per meeting and cached in the
  meeting file. Uploads aren't possible over MCP, so the LLM work it can trigger is bounded
  by the number of meetings. Set `ASRSERVE_MCP_ALLOW_LLM=0` to serve only what's already cached.
- **Stateless HTTP.** `stateless_http=True` keeps no session state between requests, so it
  works on scale-to-zero Cloud Run.

## Tests

`tests/test_mcp_server.py` calls every tool in-process, and runs a JSON-RPC `initialize` and
`tools/call` against `/mcp` on the FastAPI app.

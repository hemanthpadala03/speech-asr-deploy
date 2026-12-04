import itertools
import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from asrserve.agents.meeting_agent import (
    AgentContext,
    ChatTurn,
    MeetingAgent,
    ToolCall,
    extract_citations,
)
from asrserve.api.main import app
from asrserve.api.routes import meetings as meetings_routes
from asrserve.inference.model import TranscriptionResult, TranscriptSegment
from asrserve.meetings.models import Meeting, Segment, format_clock, parse_clock
from asrserve.meetings.retrieval import BM25, MeetingIndex, chunk_segments, tokenize
from asrserve.meetings.store import MeetingStore, load_sample_meeting


@pytest.fixture
def sample() -> Meeting:
    return load_sample_meeting()


def test_clock_round_trip():
    assert parse_clock("01:22") == 82
    assert parse_clock("1:02:05") == 3725
    assert parse_clock("[00:35]") == 35
    assert format_clock(3725) == "1:02:05"
    with pytest.raises(ValueError):
        parse_clock("soon")


def test_sample_meeting_parsed_with_speakers(sample):
    assert len(sample.segments) == 11
    assert len(load_sample_meeting("sample-checkin").segments) == 13
    assert sample.segments[0].speaker == "Sarah"
    assert sample.segments[1].start == 35 and sample.segments[0].end == 35
    assert set(sample.speakers) >= {"Sarah", "Mike", "James"}


def test_chunks_overlap_and_cover_everything(sample):
    chunks = chunk_segments(sample.segments, max_words=60, overlap=1)
    covered = {i for c in chunks for i in c.segment_ids}
    assert covered == {s.id for s in sample.segments}
    assert any(set(a.segment_ids) & set(b.segment_ids) for a, b in itertools.pairwise(chunks))


def test_bm25_prefers_matching_doc():
    bm = BM25(["warehouse cost data by SKU", "hectic quarter turnover", "steering committee review"])
    scores = bm.scores("SKU cost")
    assert scores.index(max(scores)) == 0
    assert "warehous" in tokenize("warehouses")


def test_keyword_search_finds_deadline(sample):
    index = MeetingIndex(sample, embedder=None)
    assert index.mode == "keyword"
    hits = index.search("who will send the cost data by Friday", k=2)
    times = [h.chunk.start for h in hits]
    assert any(60 <= t <= 90 for t in times)


def test_hybrid_mode_uses_both_retrievers(sample):
    class FakeEmbedder:
        name = "fake"

        def embed_passages(self, texts):
            return [[1.0, float("James" in t)] for t in texts]

        def embed_query(self, text):
            return [0.0, 1.0]

    index = MeetingIndex(sample, embedder=FakeEmbedder())
    assert index.mode == "hybrid"
    hits = index.search("data owner", k=3)
    assert any("semantic" in h.matched_by for h in hits)


def test_citations_are_checked_against_transcript(sample):
    cites = extract_citations("James sends data by Friday [01:22], [01:30]. Also [09:59].", sample)
    by_clock = {c["clock"]: c for c in cites}
    assert by_clock["01:22"]["valid"] and by_clock["01:30"]["valid"]
    assert by_clock["09:59"]["valid"] is False


class ScriptedChat:
    """Plays back a fixed list of LLM turns."""

    model = "fake/model"

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def chat(self, messages, tools, *, allow_tools):
        self.calls.append((messages, allow_tools))
        return self.turns.pop(0)


def _ctx(meeting):
    drafts = []
    return AgentContext(
        meeting=meeting,
        get_summary=lambda m: "Kickoff on fulfillment costs.",
        get_action_items=lambda m: [{"task": "Send cost data", "owner": "James", "due": "Friday", "confidence": "high", "timestamp": "01:22"}],
        save_draft=drafts.append,
    ), drafts


def test_agent_calls_tools_then_answers(sample):
    chat = ScriptedChat(
        [
            ChatTurn("", [ToolCall("c1", "search_transcript", json.dumps({"query": "cost data deadline"}))]),
            ChatTurn("", [ToolCall("c2", "read_transcript", json.dumps({"start": "01:10", "end": "01:40"}))]),
            ChatTurn("James sends the cost data by Friday [01:22].", [], 100, 20),
        ]
    )
    ctx, _ = _ctx(sample)
    events = list(MeetingAgent(chat, max_steps=4).run("Who sends the data?", ctx))
    kinds = [e["type"] for e in events]
    assert kinds.count("tool_call") == 2 and kinds.count("tool_result") == 2
    answer = events[-1]
    assert answer["type"] == "answer"
    assert answer["grounded"] == 1.0
    assert answer["tool_calls"] == 2 and answer["llm_calls"] == 3
    # tool output went back to the model as a tool message
    assert chat.calls[1][0][-1]["role"] == "tool"


def test_agent_step_limit_forces_answer(sample):
    loop = ChatTurn("", [ToolCall("x", "get_summary", "{}")])
    chat = ScriptedChat([loop, loop, ChatTurn("Done.", [])])
    ctx, _ = _ctx(sample)
    events = list(MeetingAgent(chat, max_steps=2).run("?", ctx))
    assert events[-1]["type"] == "answer"
    assert chat.calls[-1][1] is False  # last call had tools disabled


def test_agent_tool_errors_go_back_to_model(sample):
    chat = ScriptedChat(
        [
            ChatTurn("", [ToolCall("a", "read_transcript", json.dumps({"start": "later", "end": "01:00"}))]),
            ChatTurn("", [ToolCall("b", "nope", "{}")]),
            ChatTurn("", [ToolCall("c", "search_transcript", "not json")]),
            ChatTurn("Sorry.", []),
        ]
    )
    ctx, _ = _ctx(sample)
    events = list(MeetingAgent(chat, max_steps=5).run("?", ctx))
    results = [e for e in events if e["type"] == "tool_result"]
    assert all(not r["ok"] for r in results)
    assert events[-1]["type"] == "answer"


def test_agent_saves_draft_without_sending(sample):
    chat = ScriptedChat(
        [
            ChatTurn("", [ToolCall("d", "save_follow_up_draft", json.dumps({"to": "James", "subject": "Cost data", "body": "Hi"}))]),
            ChatTurn("Draft saved, not sent.", []),
        ]
    )
    ctx, drafts = _ctx(sample)
    list(MeetingAgent(chat).run("Draft a follow-up to James", ctx))
    assert drafts and drafts[0]["status"].startswith("draft")


# ------------------------------------------------------------------ API


@pytest.fixture
def client(tmp_path):
    store = MeetingStore(tmp_path)
    app.dependency_overrides[meetings_routes._store] = lambda: store
    yield TestClient(app), store
    app.dependency_overrides.clear()


def test_web_ui_and_info(client):
    c, _ = client
    assert c.get("/").status_code == 200
    info = c.get("/api/info").json()
    assert info["retrieval"]["mode"] in {"keyword", "hybrid", "loading"}
    assert "model" in info["asr"]


def test_upload_creates_meeting(client):
    c, _store = client
    fake = MagicMock()
    fake.transcribe.return_value = TranscriptionResult(
        text="hi there",
        language="en",
        segments=[TranscriptSegment(0.0, 1.5, "hi there", -0.2, 0.01)],
        duration=2.0,
        duration_after_vad=1.6,
        asr_seconds=0.4,
        options={"model": "base"},
    )
    asked = []
    app.dependency_overrides[meetings_routes._asr_loader] = lambda: (lambda size: asked.append(size) or fake)
    resp = c.post(
        "/api/meetings",
        files={"file": ("standup.wav", b"RIFF", "audio/wav")},
        data={"batch_size": "8", "model": "tiny"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["title"] == "standup"
    assert body["performance"]["rtf"] == pytest.approx(0.2)
    assert fake.transcribe.call_args.kwargs["batch_size"] == 8
    assert asked == ["tiny"]
    bad = c.post("/api/meetings", files={"file": ("a.wav", b"RIFF", "audio/wav")}, data={"model": "huge"})
    assert bad.status_code == 400
    assert c.get("/api/meetings").json()[0]["id"] == body["id"]
    assert "00:00:00,000 --> 00:00:01,500" in c.get(f"/api/meetings/{body['id']}/export.srt").text


def test_upload_rejects_non_audio(client):
    c, _ = client
    app.dependency_overrides[meetings_routes._asr_loader] = lambda: (lambda size: MagicMock())
    assert c.post("/api/meetings", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 400


def test_unknown_meeting_is_404(client):
    c, _ = client
    assert c.get("/api/meetings/doesnotexist").status_code == 404
    assert c.get("/api/meetings/..%2Fsecret").status_code == 404


def test_ask_streams_events(client):
    c, _ = client
    opened = c.post("/api/meetings/sample").json()
    assert opened["id"] == "sample-checkin"
    assert [m["ref"] for m in c.get("/api/meetings").json()] == ["M2", "M1"]
    chat = ScriptedChat(
        [
            ChatTurn("", [ToolCall("c1", "search_transcript", json.dumps({"query": "headcount"}))]),
            ChatTurn("No headcount cuts in the warehouse team [02:00].", []),
        ]
    )
    app.dependency_overrides[meetings_routes._agent_dep] = lambda: MeetingAgent(chat)
    resp = c.post("/api/meetings/sample-kickoff/ask", json={"question": "Any constraints?"})
    events = [json.loads(line) for line in resp.text.splitlines()]
    assert events[-1]["type"] == "answer" and events[-1]["grounded"] == 1.0
    qa = c.get("/api/meetings/sample-kickoff").json()["qa"]
    assert qa[-1]["question"] == "Any constraints?" and qa[-1]["grounded"] == 1.0


def test_ask_without_llm_key_reports_error(client):
    c, _ = client
    app.dependency_overrides[meetings_routes._agent_dep] = lambda: RuntimeError("GROQ_API_KEY is not set")
    resp = c.post("/api/meetings/sample-kickoff/ask", json={"question": "hi"})
    assert json.loads(resp.text.splitlines()[-1])["type"] == "error"


def test_store_round_trip(tmp_path):
    store = MeetingStore(tmp_path)
    m = Meeting(id="abc", title="t", source="upload", segments=[Segment(0, 0.0, 1.0, "x")])
    store.save(m)
    again = MeetingStore(tmp_path).get("abc")
    assert again.segments[0].text == "x"


def test_retrieval_eval_keyword_baseline():
    """Regression guard: BM25 alone must keep finding the gold lines on the sample set."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parent.parent / "scripts" / "eval_retrieval.py"
    spec = importlib.util.spec_from_file_location("eval_retrieval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    questions = json.loads(mod.QA.read_text(encoding="utf-8"))["questions"]
    result = mod.evaluate(MeetingIndex(load_sample_meeting(), embedder=None), questions, [1, 4])
    assert result["recall"][4] == 1.0
    assert result["recall"][1] >= 0.7


class _GroqParseError(Exception):
    def __init__(self):
        super().__init__("Error code: 400 - Parsing failed")
        self.status_code = 400
        self.body = {"error": {"code": "tool_use_failed", "message": "Parsing failed", "failed_generation": "..."}}


def _fake_completion(content="ok"):
    msg = MagicMock(content=content, tool_calls=None)
    return MagicMock(choices=[MagicMock(message=msg)], usage=MagicMock(prompt_tokens=10, completion_tokens=2))


def test_chat_retries_malformed_tool_calls():
    from asrserve.agents.meeting_agent import OpenAICompatibleChat

    chat = OpenAICompatibleChat.__new__(OpenAICompatibleChat)
    chat._model, chat.model = "m", "groq/m"
    chat._client = MagicMock()
    chat._client.chat.completions.create.side_effect = [_GroqParseError(), _fake_completion("fine")]
    turn = chat.chat([{"role": "user", "content": "hi"}], [], allow_tools=True)
    assert turn.content == "fine" and turn.retries == 1


def test_chat_falls_back_to_text_answer_then_gives_up():
    from asrserve.agents.meeting_agent import OpenAICompatibleChat

    chat = OpenAICompatibleChat.__new__(OpenAICompatibleChat)
    chat._model, chat.model = "m", "groq/m"
    chat._client = MagicMock()
    chat._client.chat.completions.create.side_effect = [_GroqParseError(), _GroqParseError(), _fake_completion("text only")]
    turn = chat.chat([], [], allow_tools=True)
    assert turn.retries == 2
    assert chat._client.chat.completions.create.call_args.kwargs["tool_choice"] == "none"

    chat._client.chat.completions.create.side_effect = [ValueError("other")]
    with pytest.raises(ValueError):
        chat.chat([], [], allow_tools=True)


def test_model_cache_keeps_two_most_recent(monkeypatch):
    from asrserve.inference import model as model_mod

    monkeypatch.setattr(model_mod, "WhisperASR", lambda size, *a, **k: f"asr-{size}")
    monkeypatch.setattr(model_mod, "_loaded", model_mod.OrderedDict())
    assert model_mod.get_asr_model("base") == "asr-base"
    model_mod.get_asr_model("small")
    model_mod.get_asr_model("base")  # base becomes most recent
    model_mod.get_asr_model("tiny")  # evicts small
    assert model_mod.loaded_models() == ["base", "tiny"]


def test_info_lists_selectable_models(client):
    c, _ = client
    models = c.get("/api/info").json()["asr"]["models"]
    names = [m["name"] for m in models]
    assert "base" in names and "small" in names
    assert all("loaded" in m for m in models)


# ------------------------------------------------------------------ cross-meeting


@pytest.fixture
def series():
    week1, week2 = load_sample_meeting("sample-kickoff"), load_sample_meeting("sample-checkin")
    items = {
        "sample-kickoff": [{"task": "Send 12 months of cost data", "owner": "James", "due": "Friday", "confidence": "high", "timestamp": "01:22"}],
        "sample-checkin": [{"task": "Send November data", "owner": "James", "due": "15th", "confidence": "high", "timestamp": "00:34"}],
    }
    ctx = AgentContext(
        meeting=week2,
        get_summary=lambda m: f"summary of {m.id}",
        get_action_items=lambda m: items[m.id],
        save_draft=lambda d: None,
        all_meetings=lambda: [week2, week1],
    )
    return ctx, week1, week2


def test_refs_and_previous_meetings(series):
    ctx, week1, week2 = series
    assert ctx.refs["M1"].id == week1.id and ctx.ref_of(week2) == "M2"
    assert [m.id for m in ctx.previous()] == [week1.id]
    assert ctx.resolve("m1") is week1 and ctx.resolve("current") is week2
    with pytest.raises(ValueError):
        ctx.resolve("M9")


def test_previous_action_items_carry_cross_meeting_citations(series):
    from asrserve.agents.meeting_agent import run_tool

    ctx, _, _ = series
    result, preview = run_tool("get_action_items", {"meeting": "previous"}, ctx)
    assert result["action_items"][0]["cite"] == "[M1 01:22]"
    assert "M1" in preview
    current, _ = run_tool("get_action_items", {}, ctx)
    assert current["action_items"][0]["cite"] == "[00:34]"


def test_search_all_meetings(series):
    from asrserve.agents.meeting_agent import run_tool

    ctx, _, _ = series
    result, _ = run_tool("search_transcript", {"query": "James warehouse cost data", "meeting": "all", "k": 4}, ctx)
    meetings = {p["meeting"].split(":")[0] for p in result["passages"]}
    assert meetings == {"M1", "M2"}
    lines = [line for p in result["passages"] for line in p["lines"]]
    assert any(line.startswith("[M1 ") for line in lines)
    assert any(line.startswith("[00:") for line in lines)  # current meeting has no prefix
    old, _ = run_tool("read_transcript", {"start": "01:20", "end": "01:35", "meeting": "M1"}, ctx)
    assert old["lines"][0].startswith("[M1 01:")


def test_follow_up_answer_cites_both_meetings(series):
    ctx, _, _ = series
    chat = ScriptedChat(
        [
            ChatTurn("", [ToolCall("a", "get_action_items", json.dumps({"meeting": "previous"}))]),
            ChatTurn("", [ToolCall("b", "search_transcript", json.dumps({"query": "cost data", "meeting": "current"}))]),
            ChatTurn("Partly done: promised [M1 01:22], 11 of 12 months sent [00:12].", []),
        ]
    )
    answer = list(MeetingAgent(chat).run("Did James deliver?", ctx))[-1]
    refs = {c["ref"] for c in answer["citations"]}
    assert refs == {"M1", None} and answer["grounded"] == 1.0
    system = chat.calls[0][0][0]["content"]
    assert "M1:" in system and "<- current" in system


def test_delete_meeting(client):
    c, store = client
    store.save(Meeting(id="gone", title="t", source="upload", segments=[]))
    assert c.delete("/api/meetings/gone").status_code == 200
    assert c.get("/api/meetings/gone").status_code == 404


# ------------------------------------------------------------------ public-demo features


def _fake_asr_result():
    return TranscriptionResult(
        text="hi", language="en", segments=[TranscriptSegment(0.0, 1.0, "hi", -0.1, 0.0)],
        duration=1.0, duration_after_vad=1.0, asr_seconds=0.1, options={"model": "base"},
    )


@pytest.fixture
def real_store_client(tmp_path, monkeypatch):
    """Uses the real workspace-aware store under a temp MEETINGS_DIR."""
    from asrserve.config import get_settings
    from asrserve.meetings import store as store_mod

    monkeypatch.setenv("MEETINGS_DIR", str(tmp_path))
    get_settings.cache_clear()
    store_mod.get_store.cache_clear()
    fake = MagicMock()
    fake.transcribe.return_value = _fake_asr_result()
    app.dependency_overrides[meetings_routes._asr_loader] = lambda: (lambda size: fake)
    yield TestClient(app), tmp_path
    app.dependency_overrides.clear()
    get_settings.cache_clear()
    store_mod.get_store.cache_clear()


def test_workspaces_are_isolated_and_audio_is_kept(real_store_client):
    c, root = real_store_client
    alice = {"X-Workspace": "alice-0001"}
    bob = {"X-Workspace": "bob-000002"}
    made = c.post("/api/meetings", files={"file": ("a.wav", b"RIFFDATA", "audio/wav")}, headers=alice).json()
    assert made["audio"] == f"{made['id']}.wav"
    assert [m["id"] for m in c.get("/api/meetings", headers=alice).json()] == [made["id"]]
    assert c.get("/api/meetings", headers=bob).json() == []
    assert c.get(f"/api/meetings/{made['id']}", headers=bob).status_code == 404
    audio = c.get(f"/api/meetings/{made['id']}/audio", headers=alice)
    assert audio.status_code == 200 and audio.content == b"RIFFDATA"
    assert (root / "ws" / "alice-0001" / "audio" / f"{made['id']}.wav").exists()
    c.delete(f"/api/meetings/{made['id']}", headers=alice)
    assert not (root / "ws" / "alice-0001" / "audio" / f"{made['id']}.wav").exists()
    # junk workspace ids fall back to the default workspace instead of touching the filesystem
    assert c.get("/api/meetings", headers={"X-Workspace": "../../etc"}).status_code == 200


def test_upload_rate_limit_and_length_cap(real_store_client, monkeypatch):
    from asrserve.api import ratelimit

    c, _ = real_store_client
    monkeypatch.setenv("UPLOADS_PER_HOUR", "1")
    monkeypatch.setenv("MAX_AUDIO_MINUTES", "1")
    from asrserve.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(ratelimit, "uploads", ratelimit.RateLimiter("uploads"))
    monkeypatch.setattr(meetings_routes, "probe_duration", lambda path: 120.0)
    too_long = c.post("/api/meetings", files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert too_long.status_code == 413 and "2.0 min" in too_long.json()["detail"]
    again = c.post("/api/meetings", files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert again.status_code == 429 and "Retry-After" in again.headers


def test_rate_limiter_window():
    from fastapi import HTTPException

    from asrserve.api.ratelimit import RateLimiter

    rl = RateLimiter("questions")
    rl.check("ip", 2, now=0)
    rl.check("ip", 2, now=10)
    with pytest.raises(HTTPException):
        rl.check("ip", 2, now=20)
    rl.check("ip", 2, now=3700)  # the first two have aged out
    rl.check("other", 2, now=20)
    rl.check("ip", 0, now=20)  # 0 = unlimited

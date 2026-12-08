"""Tool-calling agent that answers questions about one meeting.

A RAG chatbot runs a fixed pipeline: retrieve once, answer once. This agent
runs a loop instead. Each round the LLM either calls a tool (search the
transcript, read an exact time range, fetch the action items...) or writes
the final answer. It stops after ``max_steps`` rounds at the latest.

Every step is yielded as an event so the UI can show the trace live, and the
final answer is checked: each [mm:ss] citation must point at a real line of
the transcript (``grounded`` in the answer event).

Guardrails:
* step limit, after which the model must answer without tools;
* tool arguments validated, tool errors returned to the model as text;
* the only tool that changes state saves a draft and never sends anything.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from asrserve.meetings.models import Meeting, format_clock, parse_clock
from asrserve.meetings.retrieval import chunk_lines, get_index, hit_to_dict

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- LLM transport


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string from the model


@dataclass
class ChatTurn:
    content: str
    tool_calls: list[ToolCall]
    input_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0  # malformed tool calls that were retried
    rate_limit_waits: int = 0
    model_used: str = ""


class ToolChatClient(Protocol):
    model: str

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, allow_tools: bool) -> ChatTurn: ...


class OpenAICompatibleChat:
    """Chat-with-tools over any OpenAI-compatible API (Groq, OpenAI, vLLM, Ollama).

    Handles the three failure modes seen on Groq's free tier:
    * 400 ``tool_use_failed``: the model wrote malformed tool-call JSON. Retry with
      another temperature, then ask for a plain-text answer.
    * 400 "Tool choice is none, but model called a tool": open-weights models
      sometimes call a tool even when told not to. For text-only turns the tools
      are therefore not sent at all, and earlier tool calls are flattened to text.
    * 429 tokens-per-minute limit: wait if the server says it's short, otherwise
      switch to ``fallback_model`` (Groq limits are per model).
    """

    MAX_WAIT_S = 8.0

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        label: str = "openai",
        fallback_model: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0)
        self.model = f"{label}/{model}"
        self._label = label
        self._model = model
        self.fallback_model = fallback_model if fallback_model and fallback_model != model else None
        self._sleep = sleep

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, allow_tools: bool) -> ChatTurn:
        attempts = [(allow_tools, 0.2), (allow_tools, 0.7), (False, 0.3)] if allow_tools else [(False, 0.2), (False, 0.7)]
        last_exc: Exception | None = None
        for retries, (tools_on, temperature) in enumerate(attempts):
            kwargs: dict[str, Any] = (
                {"messages": messages, "tools": tools, "tool_choice": "auto"}
                if tools_on
                else {"messages": flatten_for_text_answer(messages)}  # no tools sent: the model can't call one
            )
            try:
                model_used, waits, resp = self._create(kwargs, temperature)
            except Exception as exc:
                if not (_is_tool_parse_error(exc) or _is_forced_tool_error(exc)):
                    raise
                log.warning("Tool-call glitch from the model (attempt %d): %s", retries + 1, exc)
                last_exc = exc
                continue
            msg = resp.choices[0].message
            calls = [
                ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments or "{}")
                for c in (msg.tool_calls or [])
            ]
            return ChatTurn(
                content=msg.content or "",
                tool_calls=calls if tools_on else [],
                input_tokens=resp.usage.prompt_tokens if resp.usage else 0,
                output_tokens=resp.usage.completion_tokens if resp.usage else 0,
                retries=retries,
                rate_limit_waits=waits,
                model_used=f"{self._label}/{model_used}",
            )
        assert last_exc is not None
        raise last_exc

    def _create(self, kwargs: dict[str, Any], temperature: float) -> tuple[str, int, Any]:
        """Call the API; on 429 wait briefly or move on to the fallback model."""
        last_exc: Exception | None = None
        waits = 0
        for model in [self._model, *([self.fallback_model] if self.fallback_model else [])]:
            for attempt in range(3):
                try:
                    return model, waits, self._client.chat.completions.create(model=model, temperature=temperature, **kwargs)
                except Exception as exc:
                    if not _is_rate_limit(exc):
                        if model != self._model and last_exc is not None:
                            raise last_exc from exc  # fallback model unusable: report the real cause
                        raise
                    last_exc = exc
                    wait = _retry_after_seconds(exc)
                    if wait is None or wait > self.MAX_WAIT_S or attempt == 2:
                        break
                    log.info("Rate limited on %s, waiting %.1fs", model, wait)
                    waits += 1
                    self._sleep(wait + 0.25)
            if self.fallback_model and model == self._model:
                log.warning("Rate limit on %s, falling back to %s", model, self.fallback_model)
        assert last_exc is not None
        raise last_exc


def flatten_for_text_answer(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn tool calls and tool results into plain text, then ask for the final answer."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "tool":
            out.append({"role": "user", "content": f"Tool result:\n{m['content']}"})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            names = ", ".join(c["function"]["name"] for c in m["tool_calls"])
            out.append({"role": "assistant", "content": f"{m.get('content') or ''}\n[looked up: {names}]".strip()})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    out.append(
        {"role": "user", "content": "Write the final answer now, using only the tool results above. Don't call tools."}
    )
    return out


_WAIT_IN_TEXT = re.compile(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)(ms|s)", re.IGNORECASE)


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    header = getattr(response, "headers", {}).get("retry-after") if response is not None else None
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    m = _WAIT_IN_TEXT.search(str(exc))
    if not m:
        return None
    minutes, value, unit = m.groups()
    seconds = float(value) / 1000 if unit.lower() == "ms" else float(value)
    return seconds + 60 * int(minutes or 0)


def _is_rate_limit(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 429 or "rate limit" in str(exc).lower()


def _is_forced_tool_error(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 400 and "tool choice is none" in str(exc).lower()


def is_rate_limit_error(exc: Exception) -> bool:
    """For the API layer: show a friendly message instead of the raw provider error."""
    return _is_rate_limit(exc)


def _is_tool_parse_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None) or {}
    err = body.get("error", body) if isinstance(body, dict) else {}
    code = err.get("code") if isinstance(err, dict) else None
    text = str(exc)
    return status == 400 and (
        code == "tool_use_failed" or "failed_generation" in text or "Parsing failed" in text
    )


def build_tool_chat_client() -> ToolChatClient:
    from asrserve.config import get_settings

    s = get_settings()
    if s.llm_provider == "groq":
        if not s.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        model = s.agent_model or s.groq_model
        return OpenAICompatibleChat(
            s.groq_api_key, model, "https://api.groq.com/openai/v1", "groq", fallback_model=s.agent_fallback_model
        )
    if s.llm_provider == "openai":
        if not s.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        return OpenAICompatibleChat(s.openai_api_key, s.agent_model or s.openai_model, None, "openai")
    raise RuntimeError("The meeting agent supports LLM_PROVIDER=groq or openai")


# ---------------------------------------------------------------- tools

_MEETING_ARG = {
    "type": "string",
    "description": "Which meeting: 'current' (default), a ref like 'M1' from the meeting list, or 'all'",
}

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_transcript",
            "description": (
                "Hybrid keyword + semantic search over transcripts. Returns the best matching passages with "
                "timestamps. Searches the current meeting unless meeting='all' or a ref like 'M1' is given. "
                "Use several short queries for multi-part questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, e.g. 'deadline for cost data'"},
                    "k": {"type": "integer", "description": "Number of passages (1-6)", "default": 4},
                    "meeting": _MEETING_ARG,
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_transcript",
            "description": "Read every line between two timestamps of one meeting, e.g. the context around a search hit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "string", "description": "Start time, 'mm:ss'"},
                    "end": {"type": "string", "description": "End time, 'mm:ss'"},
                    "meeting": {"type": "string", "description": "'current' (default) or a ref like 'M1'"},
                },
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_action_items",
            "description": (
                "Structured action items (task, owner, due, where it was agreed). meeting='current' (default), "
                "a ref like 'M1', or 'previous' for every meeting before the current one."
            ),
            "parameters": {
                "type": "object",
                "properties": {"meeting": {"type": "string", "description": "'current', 'previous' or a ref like 'M1'"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_summary",
            "description": "A short summary of one meeting. Good for broad questions ('what was this about?').",
            "parameters": {
                "type": "object",
                "properties": {"meeting": {"type": "string", "description": "'current' (default) or a ref like 'M1'"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_speaker_stats",
            "description": (
                "Talk time, share of talk time, number of turns and words per speaker, plus when each first and last "
                "spoke. For 'who talked most', 'did X say anything', participation questions. Only works when the "
                "meeting has speaker labels."
            ),
            "parameters": {
                "type": "object",
                "properties": {"meeting": {"type": "string", "description": "'current' (default) or a ref like 'M1'"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_follow_up_draft",
            "description": (
                "Save a follow-up email draft to the current meeting. Only when the user asks for an email or "
                "follow-up. The draft is saved for the user to review; it is never sent."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Recipients (names or roles)"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["subject", "body"],
            },
        },
    },
]

TOOL_LABELS = {
    "search_transcript": "Searching",
    "read_transcript": "Reading a time range",
    "get_action_items": "Getting action items",
    "get_summary": "Getting the summary",
    "get_speaker_stats": "Counting talk time",
    "save_follow_up_draft": "Saving a follow-up draft",
}

SYSTEM_PROMPT = """You answer questions about meetings, using only their transcripts.

Current meeting: {ref} "{title}" ({date}, {length}). Speakers: {speakers}.
All stored meetings, oldest first:
{meeting_list}

How to work:
- Look things up with the tools before answering. Never answer from memory or guess.
- Tools look at the current meeting by default. When the user refers to earlier meetings ("last time", "previous
  meeting", "did they finish ..."), pass meeting="all", meeting="previous" or a ref like "M1".
- For "was X done?" or follow-up questions: call get_action_items(meeting="previous"), then search the later
  meetings for each item, and give every item a status (done, partly done, open, not mentioned) with evidence
  from both meetings.
- For a question with several parts, search for each part.
- Cite every fact with the timestamp of its transcript line, in square brackets: [01:22] for the current meeting,
  [M1 01:22] for any other meeting. Only use timestamps that appear in tool results.
- Speaker names may be missing (no diarization). Labels like "Speaker 1" come from automatic voice clustering: they
  are usually right but can slip at speaker changes. If people introduce themselves ("My name is Tom"), map the
  label to the name and cite the line.
- If the transcripts don't contain the answer, say so in one sentence.
- If the user asks you to explain a concept that came up, first say what the meeting said about it (with citations),
  then you may add a short general explanation under the heading "Background (not from the meeting)", without citations.
- Be brief: a few sentences, a short list or a small table. No preamble.
- Call save_follow_up_draft only when the user asks for an email, draft or follow-up. Tell the user it was saved, not sent.
"""

# [01:22], [M1 01:22] and the full-width 【01:22】 some open-weights models (gpt-oss) prefer
_BRACKET = re.compile(r"[\[【]([^\[\]【】]{4,60})[\]】]")
_CITE_IN = re.compile(r"(?:\b(M\d+)\s*[,:]?\s+)?\b(\d{1,2}:\d{2}(?::\d{2})?)\b")


@dataclass
class AgentContext:
    """What the agent may see and do. The API builds it; tests pass fakes."""

    meeting: Meeting
    get_summary: Callable[[Meeting], str]
    get_action_items: Callable[[Meeting], list[dict[str, Any]]]
    save_draft: Callable[[dict[str, Any]], None]
    all_meetings: Callable[[], list[Meeting]] | None = None
    refs: dict[str, Meeting] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from asrserve.meetings.store import meeting_refs

        meetings = list(self.all_meetings()) if self.all_meetings else []
        if all(m.id != self.meeting.id for m in meetings):
            meetings.append(self.meeting)
        self.refs = meeting_refs(meetings)

    def ref_of(self, meeting: Meeting) -> str:
        return next(r for r, m in self.refs.items() if m.id == meeting.id)

    def prefix(self, meeting: Meeting) -> str:
        """Citation prefix: '' for the current meeting, 'M1 ' for others."""
        return "" if meeting.id == self.meeting.id else f"{self.ref_of(meeting)} "

    def resolve(self, value: Any) -> Meeting:
        key = str(value or "current").strip().strip("[]")
        if key.lower() in {"", "current", "this", "self"}:
            return self.meeting
        if key.upper() in self.refs:
            return self.refs[key.upper()]
        for m in self.refs.values():
            if m.id == key:
                return m
        raise ValueError(f"unknown meeting {value!r}; use 'current' or one of {list(self.refs)}")

    def previous(self) -> list[Meeting]:
        return [m for m in self.refs.values() if (m.created_at, m.id) < (self.meeting.created_at, self.meeting.id)]


def extract_citations(answer: str, meeting: Meeting, refs: dict[str, Meeting] | None = None) -> list[dict[str, Any]]:
    """Find [01:22] / [M1 01:22] citations in the answer and check each against the right transcript."""
    refs = refs or {}
    seen: dict[str, dict[str, Any]] = {}
    for group in _BRACKET.findall(answer):
        current_ref: str | None = None
        for ref, clock in _CITE_IN.findall(group):
            current_ref = ref or current_ref  # "[M1 01:22, 01:30]": both are M1
            target = refs.get(current_ref) if current_ref else meeting
            key = f"{current_ref or ''} {clock}".strip()
            if key in seen:
                continue
            t = parse_clock(clock)
            seg = target.segment_at(t) if target else None
            other = bool(target and target.id != meeting.id)
            seen[key] = {
                "clock": clock,
                "seconds": t,
                "ref": current_ref if (other or target is None) else None,
                "meeting_id": target.id if target else None,
                "meeting_title": target.title if other and target else None,
                "valid": seg is not None,
                "segment_id": seg.id if seg else None,
                "text": seg.text if seg else None,
            }
    return list(seen.values())


def _clip(text: str, limit: int = 3000) -> str:
    return text if len(text) <= limit else text[:limit] + " ...[truncated]"


def _items_with_cites(items: list[dict[str, Any]], prefix: str, ref: str) -> list[dict[str, Any]]:
    out = []
    for it in items:
        row = {k: it.get(k) for k in ("task", "owner", "due", "confidence")}
        row["meeting"] = ref
        ts = it.get("timestamp")
        if ts:
            row["cite"] = f"[{prefix}{str(ts).strip('[]')}]"
        out.append(row)
    return out


def run_tool(name: str, args: dict[str, Any], ctx: AgentContext) -> tuple[Any, str]:
    """Execute one tool. Returns (result for the model, short preview for the UI)."""
    if name == "search_transcript":
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("query is empty")
        k = max(1, min(int(args.get("k", 4) or 4), 6))
        scope = str(args.get("meeting") or "current")
        if scope.lower() == "all":
            from asrserve.meetings.retrieval import get_corpus_index

            corpus = get_corpus_index(list(ctx.refs.values()))
            hits = corpus.ranked(query, k=k)
            hits.sort(key=lambda h: (h.meeting.created_at, h.chunk.start))
            passages = [
                {
                    "meeting": f"{ctx.ref_of(h.meeting)}: {h.meeting.title}",
                    "lines": chunk_lines(h.chunk, h.meeting, ctx.prefix(h.meeting)),
                }
                for h in hits
            ]
            n_meetings = len({h.meeting.id for h in hits})
            return {"retrieval": corpus.mode, "passages": passages}, f"{len(passages)} passages from {n_meetings} meetings ({corpus.mode})"
        target = ctx.resolve(scope)
        index = get_index(target)
        passages = [hit_to_dict(h, target, ctx.prefix(target)) for h in index.search(query, k=k)]
        where = "" if target.id == ctx.meeting.id else f" in {ctx.ref_of(target)}"
        return {"retrieval": index.mode, "meeting": ctx.ref_of(target), "passages": passages}, f"{len(passages)} passages{where} ({index.mode})"

    if name == "read_transcript":
        target = ctx.resolve(args.get("meeting"))
        start, end = parse_clock(args["start"]), parse_clock(args["end"])
        if end <= start:
            end = start + 30
        end = min(end, start + 180)  # keep tool output bounded
        prefix = ctx.prefix(target)
        lines = [
            f"[{prefix}{format_clock(s.start)}] {s.speaker + ': ' if s.speaker else ''}{s.text}"
            for s in target.segments_between(start, end)
        ]
        where = "" if target.id == ctx.meeting.id else f" of {ctx.ref_of(target)}"
        return {"lines": lines}, f"{len(lines)} lines{where}, {format_clock(start)}-{format_clock(end)}"

    if name == "get_action_items":
        scope = str(args.get("meeting") or "current")
        targets = ctx.previous() if scope.lower() in {"previous", "earlier", "all_previous"} else [ctx.resolve(scope)]
        if not targets:
            return {"action_items": [], "note": "There are no earlier meetings."}, "no earlier meetings"
        items: list[dict[str, Any]] = []
        for m in targets:
            items += _items_with_cites(ctx.get_action_items(m), ctx.prefix(m), ctx.ref_of(m))
        refs = ", ".join(ctx.ref_of(m) for m in targets)
        return {"action_items": items}, f"{len(items)} items from {refs}"

    if name == "get_summary":
        target = ctx.resolve(args.get("meeting"))
        return {"meeting": ctx.ref_of(target), "summary": ctx.get_summary(target)}, f"summary of {ctx.ref_of(target)}"

    if name == "get_speaker_stats":
        target = ctx.resolve(args.get("meeting"))
        stats = target.speaker_stats()
        prefix = ctx.prefix(target)
        for v in stats:
            v["first"] = f"[{prefix}{format_clock(v['first'])}]"
            v["last"] = f"[{prefix}{format_clock(v['last'])}]"
        if not stats:
            return {"speakers": [], "note": "This meeting has no speaker labels."}, "no speaker labels"
        return {"meeting": ctx.ref_of(target), "speakers": stats}, f"{len(stats)} speakers"

    if name == "save_follow_up_draft":
        draft = {
            "to": str(args.get("to", "")),
            "subject": str(args["subject"]),
            "body": str(args["body"]),
            "status": "draft (not sent)",
        }
        ctx.save_draft(draft)
        return {"saved": True, "status": "draft saved, not sent"}, f"Draft saved: {draft['subject']}"
    raise ValueError(f"unknown tool {name}")


class MeetingAgent:
    def __init__(self, client: ToolChatClient, *, max_steps: int = 6):
        self.client = client
        self.max_steps = max_steps

    def run(self, question: str, ctx: AgentContext, history: list[dict[str, str]] | None = None) -> Iterator[dict[str, Any]]:
        m = ctx.meeting
        listing = [
            f"- {ref}: {mm.title} ({mm.created_at[:10]}, {format_clock(mm.end_time)})"
            + (" <- current" if mm.id == m.id else "")
            for ref, mm in list(ctx.refs.items())[-20:]
        ]
        system = SYSTEM_PROMPT.format(
            ref=ctx.ref_of(m),
            title=m.title,
            date=m.created_at[:10],
            length=format_clock(m.end_time),
            speakers=", ".join(m.speakers) or "not labelled (no speaker diarization yet)",
            meeting_list="\n".join(listing),
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for turn in (history or [])[-4:]:
            if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                messages.append({"role": turn["role"], "content": str(turn["content"])[:2000]})
        messages.append({"role": "user", "content": question})

        t0 = time.perf_counter()
        usage = {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0, "tool_calls": 0, "retries": 0, "rate_limit_waits": 0}
        models_used: list[str] = []
        tools_used: list[str] = []
        for step in range(1, self.max_steps + 2):
            allow_tools = step <= self.max_steps
            yield {"type": "thinking", "step": step}
            t_llm = time.perf_counter()
            turn = self.client.chat(messages, TOOLS, allow_tools=allow_tools)
            usage["llm_calls"] += 1
            usage["input_tokens"] += turn.input_tokens
            usage["output_tokens"] += turn.output_tokens
            usage["retries"] += turn.retries
            usage["rate_limit_waits"] += turn.rate_limit_waits
            if turn.model_used and turn.model_used not in models_used:
                models_used.append(turn.model_used)
            llm_ms = round((time.perf_counter() - t_llm) * 1000)

            if not turn.tool_calls:
                answer = turn.content.strip() or "I couldn't produce an answer."
                citations = extract_citations(answer, m, ctx.refs)
                valid = sum(c["valid"] for c in citations)
                yield {
                    "type": "answer",
                    "text": answer,
                    "citations": citations,
                    "grounded": (valid / len(citations)) if citations else None,
                    "steps": step,
                    "latency_ms": round((time.perf_counter() - t0) * 1000),
                    "last_llm_ms": llm_ms,
                    "model": ", ".join(models_used) or self.client.model,
                    "route": "agent",
                    "tools_used": tools_used,
                    **usage,
                }
                return

            messages.append(
                {
                    "role": "assistant",
                    "content": turn.content or "",
                    "tool_calls": [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                        for c in turn.tool_calls
                    ],
                }
            )
            for call in turn.tool_calls:
                usage["tool_calls"] += 1
                tools_used.append(call.name)
                try:
                    args = json.loads(call.arguments or "{}")
                    if not isinstance(args, dict):
                        raise TypeError("arguments must be a JSON object")
                except (json.JSONDecodeError, TypeError) as exc:
                    args, result, preview, ok = {}, {"error": f"bad arguments: {exc}"}, "bad arguments", False
                else:
                    yield {"type": "tool_call", "step": step, "name": call.name, "label": TOOL_LABELS.get(call.name, call.name), "args": args}
                    t_tool = time.perf_counter()
                    try:
                        result, preview = run_tool(call.name, args, ctx)
                        ok = True
                    except Exception as exc:  # noqa: BLE001 -- tool errors go back to the model, not up the stack
                        result, preview, ok = {"error": str(exc)}, f"error: {exc}", False
                    tool_ms = round((time.perf_counter() - t_tool) * 1000)
                    yield {
                        "type": "tool_result",
                        "step": step,
                        "name": call.name,
                        "ok": ok,
                        "preview": preview,
                        "result": result,
                        "ms": tool_ms,
                        "llm_ms": llm_ms,
                    }
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": _clip(json.dumps(result, ensure_ascii=False))}
                )

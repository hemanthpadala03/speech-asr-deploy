"""End-to-end answer quality: the agent vs a classic one-shot RAG baseline.

Both use the same LLM, the same retrieval index and the same scoring:
  correct     the answer contains the expected facts (keyword groups)
  cited_gold  at least one valid citation points at a gold line
  grounded    share of citations that match a real transcript line
plus latency, model calls and tokens.

Classic RAG = retrieve the top-k chunks for the question once (across all meetings for
the cross-meeting set), one LLM call, no tools. That is the "before" for the agent.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from asrserve.agents.meeting_agent import (
    AgentContext,
    MeetingAgent,
    ToolChatClient,
    extract_citations,
    is_rate_limit_error,
)
from asrserve.meetings.models import Meeting
from asrserve.meetings.retrieval import chunk_lines, get_corpus_index, get_index
from asrserve.meetings.store import load_sample_meeting, meeting_refs

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "eval"

RAG_SYSTEM = (
    "Answer the question using only the transcript passages below. Cite every fact with the timestamp "
    "of its line exactly as written, like [01:22] or [M1 01:22]. If the passages don't contain the answer, "
    "say so. Be brief.\n\nPassages:\n{passages}"
)


def load_sets() -> dict[str, dict]:
    single = json.loads((FIXTURES / "sample_meeting_qa.json").read_text(encoding="utf-8"))
    cross = json.loads((FIXTURES / "cross_meeting_qa.json").read_text(encoding="utf-8"))
    return {"single": single, "cross": cross}


def _score(answer: str, citations: list[dict], item: dict, meeting: Meeting, refs: dict[str, Meeting]) -> dict:
    text = answer.lower()
    correct = all(any(w.lower() in text for w in group) for group in item["expect"])
    gold = item["gold"]
    gold_by_meeting = gold if isinstance(gold, dict) else {meeting.id: gold}
    gold_ids = set()
    for mid, starts in gold_by_meeting.items():
        target = next((m for m in refs.values() if m.id == mid), None)
        if target:
            gold_ids |= {(mid, s.id) for s in target.segments if s.start in starts}
    cited_gold = any((c.get("meeting_id") or meeting.id, c["segment_id"]) in gold_ids for c in citations if c["valid"])
    valid = [c["valid"] for c in citations]
    return {"correct": correct, "cited_gold": cited_gold, "grounded": (sum(valid) / len(valid)) if valid else None}


def _with_rate_limit_retry(fn: Callable[[], Any], log: Callable[[str], None], tries: int = 4) -> Any:
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:
            if not is_rate_limit_error(exc) or attempt == tries - 1:
                raise
            log("   rate limited, waiting 30 s")
            time.sleep(30)
    return None


def run_rag(client: ToolChatClient, question: str, meeting: Meeting, refs: dict[str, Meeting], cross: bool, k: int = 4) -> dict:
    ref_of = {m.id: r for r, m in refs.items()}
    if cross:
        hits = get_corpus_index(list(refs.values())).ranked(question, k=k)
        lines = [line for h in hits for line in chunk_lines(h.chunk, h.meeting, "" if h.meeting.id == meeting.id else f"{ref_of[h.meeting.id]} ")]
    else:
        lines = [line for h in get_index(meeting).search(question, k=k) for line in chunk_lines(h.chunk, meeting)]
    messages = [{"role": "system", "content": RAG_SYSTEM.format(passages="\n".join(lines))}, {"role": "user", "content": question}]
    t0 = time.perf_counter()
    turn = client.chat(messages, [], allow_tools=False)
    return {
        "text": turn.content,
        "citations": extract_citations(turn.content, meeting, refs),
        "latency_s": time.perf_counter() - t0,
        "llm_calls": 1,
        "tool_calls": 0,
        "tokens": turn.input_tokens + turn.output_tokens,
    }


def run_agent(agent: MeetingAgent, question: str, meeting: Meeting, all_meetings: list[Meeting], copilot: Any) -> dict:
    cache: dict[str, Any] = {}

    def summary(m: Meeting) -> str:
        if ("s", m.id) not in cache:
            cache[("s", m.id)] = copilot.run_task("summarize", transcript=m.transcript_text()).text
        return cache[("s", m.id)]

    def actions(m: Meeting) -> list:
        if ("a", m.id) not in cache:
            resp = copilot.run_task("extract_action_items", transcript=m.transcript_text())
            cache[("a", m.id)] = (resp.structured or {}).get("action_items", [])
        return cache[("a", m.id)]

    ctx = AgentContext(meeting=meeting, get_summary=summary, get_action_items=actions, save_draft=lambda d: None,
                       all_meetings=lambda: all_meetings)
    answer = None
    for ev in agent.run(question, ctx):
        if ev["type"] == "answer":
            answer = ev
    if answer is None:
        raise RuntimeError("no answer")
    return {
        "text": answer["text"],
        "citations": answer["citations"],
        "latency_s": answer["latency_ms"] / 1000,
        "llm_calls": answer["llm_calls"],
        "tool_calls": answer["tool_calls"],
        "tokens": answer["input_tokens"] + answer["output_tokens"],
        "refs": ctx.refs,
    }


def evaluate(
    client: ToolChatClient,
    copilot: Any,
    *,
    modes: tuple[str, ...] = ("rag", "agent"),
    limit: int = 0,
    pause: float = 20.0,
    log: Callable[[str], None] = print,
    max_steps: int = 6,
) -> dict[str, Any]:
    kickoff, checkin = load_sample_meeting("sample-kickoff"), load_sample_meeting("sample-checkin")
    all_meetings = [kickoff, checkin]
    refs_all = meeting_refs(all_meetings)
    sets = load_sets()
    agent = MeetingAgent(client, max_steps=max_steps)
    results: dict[str, Any] = {}
    for mode in modes:
        rows = []
        for set_name, spec in sets.items():
            meeting = checkin if set_name == "cross" else kickoff
            refs = refs_all if set_name == "cross" else meeting_refs([meeting])
            questions = spec["questions"][:limit] if limit else spec["questions"]
            for item in questions:
                try:
                    q, cross = item["q"], set_name == "cross"
                    if mode == "rag":
                        out = _with_rate_limit_retry(
                            lambda q=q, m=meeting, r=refs, x=cross: run_rag(client, q, m, r, x), log
                        )
                    else:
                        meetings = all_meetings if cross else [meeting]
                        out = _with_rate_limit_retry(
                            lambda q=q, m=meeting, ms=meetings: run_agent(agent, q, m, ms, copilot), log
                        )
                        refs = out.pop("refs", refs)
                    row = {"set": set_name, "q": item["q"], **_score(out["text"], out["citations"], item, meeting, refs),
                           **{k: out[k] for k in ("latency_s", "llm_calls", "tool_calls", "tokens")}, "answer": out["text"], "ok": True}
                except Exception as exc:  # noqa: BLE001
                    row = {"set": set_name, "q": item["q"], "ok": False, "correct": False, "cited_gold": False,
                           "grounded": None, "error": str(exc)[:300]}
                rows.append(row)
                log(f"  {mode:5} {'OK ' if row['correct'] else 'BAD'} {row.get('latency_s', 0):5.1f}s  {item['q'][:70]}")
                time.sleep(pause)
        results[mode] = {"summary": summarize(rows), "rows": rows}
    return results


def summarize(rows: list[dict]) -> dict[str, Any]:
    def part(subset: list[dict]) -> dict[str, Any]:
        done = [r for r in subset if r.get("ok")]
        grounded = [r["grounded"] for r in done if r.get("grounded") is not None]
        n = len(subset)
        return {
            "questions": n,
            "correct": round(sum(r["correct"] for r in subset) / n, 3) if n else None,
            "cited_gold": round(sum(r["cited_gold"] for r in subset) / n, 3) if n else None,
            "grounded": round(statistics.mean(grounded), 3) if grounded else None,
            "median_latency_s": round(statistics.median(r["latency_s"] for r in done), 2) if done else None,
            "mean_llm_calls": round(statistics.mean(r["llm_calls"] for r in done), 2) if done else None,
            "mean_tokens": round(statistics.mean(r["tokens"] for r in done)) if done else None,
            "errors": n - len(done),
        }

    return {
        "all": part(rows),
        "single_meeting": part([r for r in rows if r["set"] == "single"]),
        "cross_meeting": part([r for r in rows if r["set"] == "cross"]),
    }


def rescore(agent_results: dict[str, Any]) -> dict[str, Any]:
    """Re-score stored answers with the current scoring/citation code (no LLM calls)."""
    kickoff, checkin = load_sample_meeting("sample-kickoff"), load_sample_meeting("sample-checkin")
    refs_all = meeting_refs([kickoff, checkin])
    items = {i["q"]: (name, i) for name, spec in load_sets().items() for i in spec["questions"]}
    for mode in ("rag", "agent"):
        block = agent_results.get(mode)
        if not block:
            continue
        for row in block["rows"]:
            if not row.get("ok") or row["q"] not in items:
                continue
            set_name, item = items[row["q"]]
            meeting = checkin if set_name == "cross" else kickoff
            refs = refs_all if set_name == "cross" else meeting_refs([meeting])
            cites = extract_citations(row["answer"], meeting, refs)
            row.update(_score(row["answer"], cites, item, meeting, refs))
        block["summary"] = summarize(block["rows"])
    return agent_results

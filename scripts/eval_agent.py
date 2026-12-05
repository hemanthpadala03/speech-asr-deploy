"""End-to-end agent eval on the sample meeting (needs an LLM key, e.g. GROQ_API_KEY).

For each gold question it runs the real agent and scores:
  correct      the answer contains the expected facts (keyword check per fact)
  cited gold   at least one citation points at a gold line
  grounded     share of citations that point at a real transcript line
  latency, LLM calls, tool calls, tokens

Usage:
  python scripts/eval_agent.py               # all questions
  python scripts/eval_agent.py --limit 4     # quick run (Groq free tier: mind the rate limit)

Writes benchmarks/agent_eval.md. Keyword scoring is cheap and reproducible;
an LLM-as-judge for faithfulness would be the next step.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from asrserve.agents.assistant import Assistant
from asrserve.agents.meeting_agent import (
    AgentContext,
    MeetingAgent,
    build_tool_chat_client,
)
from asrserve.config import get_settings
from asrserve.meetings.store import load_sample_meeting

ROOT = Path(__file__).resolve().parent.parent
QA = ROOT / "tests" / "fixtures" / "eval" / "sample_meeting_qa.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between questions (rate limits)")
    args = ap.parse_args()

    questions = json.loads(QA.read_text(encoding="utf-8"))["questions"]
    if args.limit:
        questions = questions[: args.limit]
    meeting = load_sample_meeting()
    copilot = Assistant.load("case_team_copilot")
    agent = MeetingAgent(build_tool_chat_client(), max_steps=get_settings().agent_max_steps)
    cache: dict[str, object] = {}

    def summary(_m: object = None) -> str:
        if "s" not in cache:
            cache["s"] = copilot.run_task("summarize", transcript=meeting.transcript_text()).text
        return cache["s"]

    def actions(_m: object = None) -> list:
        if "a" not in cache:
            resp = copilot.run_task("extract_action_items", transcript=meeting.transcript_text())
            cache["a"] = (resp.structured or {}).get("action_items", [])
        return cache["a"]

    rows = []
    for item in questions:
        ctx = AgentContext(meeting=meeting, get_summary=summary, get_action_items=actions, save_draft=lambda d: None)
        answer = None
        try:
            for ev in agent.run(item["q"], ctx):
                if ev["type"] == "answer":
                    answer = ev
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR on {item['q']!r}: {exc}")
        if answer is None:
            rows.append({"q": item["q"], "correct": False, "cited_gold": False, "grounded": None, "latency": None})
            continue
        text = answer["text"].lower()
        correct = all(any(w.lower() in text for w in group) for group in item["expect"])
        gold_segs = {s.id for s in meeting.segments if s.start in item["gold"]}
        cited_gold = any(c["segment_id"] in gold_segs for c in answer["citations"] if c["valid"])
        rows.append(
            {
                "q": item["q"],
                "correct": correct,
                "cited_gold": cited_gold,
                "grounded": answer["grounded"],
                "latency": answer["latency_ms"] / 1000,
                "llm_calls": answer["llm_calls"],
                "tool_calls": answer["tool_calls"],
                "tokens": answer["input_tokens"] + answer["output_tokens"],
                "answer": answer["text"],
            }
        )
        print(f"{'OK ' if correct else 'BAD'} {answer['latency_ms'] / 1000:5.1f}s  {item['q']}")
        time.sleep(args.pause)

    done = [r for r in rows if r["latency"] is not None]
    n = len(rows)
    grounded = [r["grounded"] for r in done if r["grounded"] is not None]

    def mean(key: str) -> float:
        return statistics.mean(r[key] for r in done) if done else 0.0

    s = get_settings()
    lines = [
        f"# Agent eval ({datetime.now(UTC):%Y-%m-%d})",
        "",
        (f"Model: `{s.llm_provider}/{s.groq_model if s.llm_provider == 'groq' else s.openai_model}`, "
        f"max {s.agent_max_steps} tool rounds, {n} questions on the sample meeting."),
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Correct answers | {sum(r['correct'] for r in rows)}/{n} ({sum(r['correct'] for r in rows) / n:.0%}) |",
        f"| Cites a gold line | {sum(r['cited_gold'] for r in rows)}/{n} |",
        f"| Citations that match a real line | {statistics.mean(grounded):.0%} |" if grounded else "| Citations that match a real line | n/a |",
        f"| Median latency | {statistics.median(r['latency'] for r in done):.1f} s |" if done else "| Median latency | n/a |",
        f"| Mean LLM calls / tool calls | {mean('llm_calls'):.1f} / {mean('tool_calls'):.1f} |",
        f"| Mean tokens per question | {mean('tokens'):.0f} |",
        "",
        "## Answers",
        "",
    ]
    for r in rows:
        mark = "correct" if r["correct"] else "WRONG"
        lines += [f"**{r['q']}** ({mark})", "", r.get("answer", "(no answer)"), ""]
    out = ROOT / "benchmarks" / "agent_eval.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

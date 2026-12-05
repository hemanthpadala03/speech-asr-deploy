"""Retrieval eval: does transcript search find the lines that answer each question?

recall@k  share of questions where a gold line is inside one of the top-k chunks
MRR       mean of 1/rank of the first chunk that contains a gold line
"""

from __future__ import annotations

import json
from pathlib import Path

from asrserve.meetings.retrieval import MeetingIndex

QA = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "eval" / "sample_meeting_qa.json"


def contains_gold(hit, gold: list[float]) -> bool:
    return any(hit.chunk.start <= g < max(hit.chunk.end, hit.chunk.start + 0.5) for g in gold)


def evaluate(index: MeetingIndex, questions: list[dict], ks: list[int]) -> dict:
    kmax = max(ks)
    recall = dict.fromkeys(ks, 0)
    rr = 0.0
    misses = []
    for item in questions:
        ranked = index.ranked(item["q"], k=kmax)
        first = next((i for i, h in enumerate(ranked, start=1) if contains_gold(h, item["gold"])), None)
        rr += 1 / first if first else 0.0
        for k in ks:
            recall[k] += bool(first and first <= k)
        if not first or first > 1:
            misses.append((item["q"], first))
    n = len(questions)
    return {"recall": {k: v / n for k, v in recall.items()}, "mrr": rr / n, "misses": misses, "chunks": len(index.chunks)}


def load_questions() -> list[dict]:
    return json.loads(QA.read_text(encoding="utf-8"))["questions"]

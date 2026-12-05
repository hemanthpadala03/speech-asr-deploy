"""Retrieval eval: does search_transcript find the lines that answer each question?

Metrics per retriever over the gold Q&A set (tests/fixtures/eval/*.json):
  recall@k  share of questions where a gold line is inside one of the top-k chunks
  MRR       mean of 1/rank of the first chunk that contains a gold line

Usage:
  python scripts/eval_retrieval.py              # keyword (BM25) and, if fastembed works, hybrid
  python scripts/eval_retrieval.py --k 1 2 4

Writes benchmarks/retrieval_eval.md. Free and offline apart from the one-time
embedding model download, so it can run in CI on every change.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from asrserve.meetings.retrieval import FastEmbedder, MeetingIndex
from asrserve.meetings.store import load_sample_meeting

ROOT = Path(__file__).resolve().parent.parent
# The logic lives in the package so the benchmark suite and tests share it.
from asrserve.bench.retrieval_eval import QA, contains_gold, evaluate

__all__ = ["QA", "contains_gold", "evaluate"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    args = ap.parse_args()

    questions = json.loads(QA.read_text(encoding="utf-8"))["questions"]
    meeting = load_sample_meeting()
    runs = {"keyword (BM25)": MeetingIndex(meeting, embedder=None)}
    if os.environ.get("USE_EMBEDDINGS", "true").lower() in {"0", "false", "no"}:
        print("USE_EMBEDDINGS is off: keyword retrieval only")
    else:
        try:
            runs[f"hybrid (BM25 + {args.embedding_model.split('/')[-1]}, RRF)"] = MeetingIndex(
                meeting, embedder=FastEmbedder(args.embedding_model)
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Skipping hybrid: {exc}")

    lines = [
        f"# Retrieval eval ({datetime.now(UTC):%Y-%m-%d})",
        "",
        f"{len(questions)} questions on the sample meeting, gold lines from `{QA.relative_to(ROOT)}`.",
        "",
        "| Retriever | " + " | ".join(f"recall@{k}" for k in args.k) + " | MRR |",
        "|---|" + "---|" * (len(args.k) + 1),
    ]
    for name, index in runs.items():
        r = evaluate(index, questions, args.k)
        lines.append(f"| {name} | " + " | ".join(f"{r['recall'][k]:.0%}" for k in args.k) + f" | {r['mrr']:.2f} |")
        print(f"{name}: recall={ {k: round(v, 2) for k, v in r['recall'].items()} } MRR={r['mrr']:.2f}")
        for q, rank in r["misses"]:
            print(f"   not first: {q!r} -> rank {rank}")

    out = ROOT / "benchmarks" / "retrieval_eval.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

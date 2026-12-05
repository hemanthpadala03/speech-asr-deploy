"""Export stored meetings and every agent answer to flat tables for analysis.

    python scripts/export_usage.py                     # reads MEETINGS_DIR (default data/meetings)
    python scripts/export_usage.py --dir /data/meetings --out data/exports

Writes meetings.csv, answers.csv and usage.csv (plus .parquet when pyarrow is installed)
for notebooks/benchmark_analysis.ipynb. Workspace ids are hashed, question text is kept
only if --with-text is given.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from asrserve.config import get_settings


def workspace_of(path: Path, root: Path) -> str:
    rel = path.relative_to(root).parts
    raw = rel[1] if len(rel) > 2 and rel[0] == "ws" else "default"
    return hashlib.sha1(raw.encode()).hexdigest()[:8]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=get_settings().meetings_dir)
    ap.add_argument("--out", default="data/exports")
    ap.add_argument("--with-text", action="store_true", help="include question text")
    args = ap.parse_args()
    root, out = Path(args.dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meetings, answers, usage = [], [], []
    for path in sorted(root.rglob("*.json")):
        if path.parent.name == "meta":
            stats = json.loads(path.read_text(encoding="utf-8"))
            usage.append({"workspace": workspace_of(path.parent, root), **stats.get("questions", {}),
                          **{k: v for k, v in stats.items() if isinstance(v, int | float)}})
            continue
        try:
            m = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if "segments" not in m:
            continue
        ws = workspace_of(path, root)
        p = m.get("performance") or {}
        meetings.append({
            "workspace": ws, "meeting_id": m["id"], "source": m.get("source"), "created_at": m.get("created_at"),
            "duration_s": m.get("duration"), "segments": len(m["segments"]), "speakers": len({s.get("speaker") for s in m["segments"] if s.get("speaker")}),
            "whisper_model": p.get("model"), "batch_size": p.get("batch_size"), "vad": p.get("vad_filter"),
            "asr_seconds": p.get("asr_seconds"), "rtf": p.get("rtf"), "silence_removed_s": p.get("silence_removed"),
            "questions": len(m.get("qa", [])), "has_audio": bool(m.get("audio")),
        })
        for q in m.get("qa", []):
            row = {
                "workspace": ws, "meeting_id": m["id"], "asked_at": q.get("asked_at"),
                "llm_calls": q.get("llm_calls"), "tool_calls": q.get("tool_calls"),
                "input_tokens": q.get("input_tokens"), "output_tokens": q.get("output_tokens"),
                "latency_ms": q.get("latency_ms"), "grounded": q.get("grounded"), "retries": q.get("retries"),
                "citations": len(q.get("citations") or []), "tools_used": ";".join(q.get("tools_used") or []),
                "model": q.get("model"), "cacheable": q.get("cacheable"),
                "cross_meeting": any(c.get("ref") for c in (q.get("citations") or [])),
            }
            if args.with_text:
                row["question"] = q.get("question")
            answers.append(row)

    for name, rows in (("meetings", meetings), ("answers", answers), ("usage", usage)):
        if not rows:
            continue
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq.write_table(pa.Table.from_pylist(rows), out / f"{name}.parquet")
        except ImportError:
            pass
    print(f"{len(meetings)} meetings, {len(answers)} answers, {len(usage)} workspaces -> {out}")


if __name__ == "__main__":
    main()

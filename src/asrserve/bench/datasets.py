"""A small labelled speech test set for word error rate.

LibriSpeech "dummy" (hf-internal-testing/librispeech_asr_dummy): 73 clips of clean
read English with human transcripts, a few MB. Downloaded once to a cache folder,
then written out as audio files plus references.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = "hf-internal-testing/librispeech_asr_dummy"


def load_librispeech_dummy(cache_dir: Path, limit: int = 0) -> list[dict]:
    """Returns [{"path", "text", "id"}]. Needs huggingface_hub (comes with faster-whisper) and pyarrow."""
    cache_dir = Path(cache_dir)
    index = cache_dir / "index.json"
    if index.exists():
        items = json.loads(index.read_text(encoding="utf-8"))
        # The index may have been written on another machine: look files up next to it.
        for i in items:
            local = cache_dir / Path(i["path"].replace("\\", "/")).name
            if not Path(i["path"]).exists() and local.exists():
                i["path"] = str(local)
        if all(Path(i["path"]).exists() for i in items):
            return items[:limit] if limit else items

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")]
    preferred = [f for f in files if "clean" in f] or files
    if not preferred:
        raise RuntimeError(f"no parquet files found in {REPO}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    for name in sorted(preferred):
        table = pq.read_table(hf_hub_download(REPO, name, repo_type="dataset")).to_pylist()
        for row in table:
            audio = row.get("audio") or {}
            data = audio.get("bytes")
            if not data:
                continue
            clip_id = str(row.get("id") or len(items))
            suffix = Path(audio.get("path") or "x.flac").suffix or ".flac"
            path = cache_dir / f"{clip_id}{suffix}"
            path.write_bytes(data)
            items.append({"id": clip_id, "path": str(path), "text": row.get("text", "")})
    index.write_text(json.dumps(items), encoding="utf-8")
    return items[:limit] if limit else items

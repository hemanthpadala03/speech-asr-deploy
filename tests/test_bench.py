"""Benchmark suite logic: headline maths, CV phrasing, workers in fake mode, agent-vs-RAG eval."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from asrserve.agents.meeting_agent import ChatTurn, ToolCall
from asrserve.bench.metrics import edit_counts, wer, words

ROOT = Path(__file__).parent.parent


def _suite():
    spec = importlib.util.spec_from_file_location("benchmark_suite", ROOT / "scripts" / "benchmark_suite.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wer_normalises_case_punctuation_and_numbers():
    assert words("Mister Quilter's, TWO apples!") == ["mister", "quilters", "2", "apples"]
    assert wer("the cat sat", "the cat sat") == 0
    assert wer("the cat sat", "the cat") == pytest.approx(1 / 3)
    assert edit_counts("a b c d", "a x c d e") == (2, 4)


def test_headlines_and_cv_lines():
    suite = _suite()
    results = {
        "asr_accuracy": {"rows": [
            {"ok": True, "model": "base", "device": "cpu", "compute_type": "int8", "asr_s": 6.0, "wer": 0.06, "model_memory_mb": 300},
            {"ok": True, "model": "base", "device": "cpu", "compute_type": "float32", "asr_s": 10.0, "wer": 0.058, "model_memory_mb": 600},
            {"ok": True, "model": "small", "device": "cpu", "compute_type": "int8", "asr_s": 18.0, "wer": 0.04, "model_memory_mb": 800},
        ]},
        "asr_decoding": {"rows": [
            {"ok": True, "label": "Baseline", "asr_s": 22.6, "rtf": 0.095, "config": {"device": "cpu"}, "time_change_pct": 0.0, "agreement_with_baseline": 1.0},
            {"ok": True, "label": "+ Batched x8", "asr_s": 9.0, "rtf": 0.038, "config": {"device": "cpu"}, "time_change_pct": -60.2, "agreement_with_baseline": 0.97},
        ]},
        "retrieval": {"keyword": {"recall": {"1": 0.75}, "mrr": 0.875}, "hybrid": {"recall": {"1": 0.917}, "mrr": 0.958}},
        "agent": {
            "rag": {"summary": {"all": {"correct": 0.6, "cited_gold": 0.5, "median_latency_s": 1.0, "mean_tokens": 1500}, "cross_meeting": {"correct": 0.25}}},
            "agent": {"summary": {"all": {"correct": 0.9, "cited_gold": 0.8, "median_latency_s": 3.0, "mean_tokens": 5000}, "cross_meeting": {"correct": 1.0}}},
        },
    }
    heads = suite.headlines(results)
    areas = [h["area"] for h in heads]
    assert areas == ["Quantization (Whisper)", "Model choice", "Decoding pipeline", "Retrieval", "Agent"]
    assert heads[0]["speed_change_pct"] == -40.0 and heads[0]["memory_change_pct"] == -50.0
    lines = suite.cv_lines(heads)
    assert any("40% faster" in line and "50% less memory" in line for line in lines)
    assert any("60%" in line and "97%" in line for line in lines)
    assert any("0.88 to 0.96" in line for line in lines)
    assert any("agent 90% correct, RAG 60%" in line and "3.3x the tokens" in line for line in lines)
    # regressions are never phrased as improvements
    results["asr_decoding"]["rows"][1]["time_change_pct"] = 5.0
    results["asr_decoding"]["rows"][1]["asr_s"] = 23.7
    assert not any("Cut transcription time" in line for line in suite.cv_lines(suite.headlines(results)))


def test_asr_worker_runs_in_a_subprocess(tmp_path):
    clip = tmp_path / "a.flac"
    clip.write_bytes(b"x")
    cfg = {"model": "tiny", "compute_type": "int8", "files": [str(clip)], "references": ["hello big world"]}
    env = {**os.environ, "ASRSERVE_BENCH_FAKE": "1"}
    out = subprocess.run([sys.executable, "-m", "asrserve.bench.asr_worker"], input=json.dumps(cfg),
                         capture_output=True, text=True, env=env, check=True).stdout
    res = json.loads(out.split("@@RESULT@@")[-1])
    assert res["ok"] and res["wer"] == pytest.approx(1 / 3, abs=1e-3) and res["rtf"] > 0


def test_agent_beats_rag_eval_with_scripted_models():
    from asrserve.bench import agent_eval

    class Chat:
        model = "fake/m"

        def chat(self, messages, tools, *, allow_tools):
            if not tools:  # one-shot RAG: a vague answer without the facts
                return ChatTurn("Not sure.", [], 100, 10)
            if not any(m["role"] == "tool" for m in messages):
                return ChatTurn("", [ToolCall("a", "search_transcript", json.dumps({"query": messages[-1]["content"]}))], 300, 20)
            return ChatTurn("James sends it by Friday; 11 months; draft; flat; carrier contracts [01:22]", [], 400, 30)

    class Copilot:
        def run_task(self, *a, **k):
            raise AssertionError("not needed")

    res = agent_eval.evaluate(Chat(), Copilot(), limit=2, pause=0, log=lambda m: None)
    assert res["rag"]["summary"]["all"]["correct"] == 0
    assert res["agent"]["summary"]["all"]["correct"] > 0.5
    assert res["agent"]["summary"]["all"]["mean_llm_calls"] == 2
    assert res["agent"]["summary"]["cross_meeting"]["questions"] == 2

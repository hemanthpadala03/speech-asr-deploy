"""Gradio demo UI, shared by the Hugging Face Space and the Docker image.

Record or upload audio -> faster-whisper transcript (timestamped) -> LLM summary
+ action items, with the raw Whisper output and timing shown for inspection.
"""

from __future__ import annotations

import html
import tempfile
import time
from pathlib import Path

import gradio as gr

from asrserve.agents.assistant import Assistant
from asrserve.config import get_settings
from asrserve.inference.model import TranscriptionResult, get_asr
from asrserve.inference.postprocess import format_clock, to_json, to_srt

MAX_AUDIO_SECONDS = 300  # keep the free CPU queue short
SAMPLE_TRANSCRIPT = (Path(__file__).parent / "sample_transcript.txt").read_text(encoding="utf-8")

THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")
CSS = """
.ts-list {max-height: 420px; overflow-y: auto; font-size: 14px; line-height: 1.55}
.ts-row {display: flex; gap: 12px; padding: 4px 0; border-bottom: 1px solid var(--border-color-primary)}
.ts-time {flex: 0 0 auto; font-family: var(--font-mono); color: var(--body-text-color-subdued); min-width: 110px}
.ts-low {opacity: 0.6}
"""

_copilot: Assistant | None = None


def copilot() -> Assistant:
    global _copilot
    if _copilot is None:
        _copilot = Assistant.load("case_team_copilot")
    return _copilot


def audio_seconds(path: str) -> float:
    import av  # installed with faster-whisper

    with av.open(path) as c:
        return float(c.duration / 1_000_000) if c.duration else 0.0


def format_items(structured: dict | None) -> list[list[str]]:
    rows = []
    for it in (structured or {}).get("action_items", []):
        rows.append([it.get("task", ""), it.get("owner") or "-", it.get("due") or "-", str(it.get("confidence", ""))])
    return rows


def transcript_html(result: TranscriptionResult) -> str:
    if not result.segments:
        return "<p><em>No speech detected.</em></p>"
    rows = []
    for s in result.segments:
        low = " ts-low" if (s.avg_logprob is not None and s.avg_logprob < -1.0) else ""
        rows.append(
            f"<div class='ts-row{low}'><span class='ts-time'>{format_clock(s.start)} - {format_clock(s.end)}</span>"
            f"<span>{html.escape(s.text)}</span></div>"
        )
    return "<div class='ts-list'>" + "".join(rows) + "</div>"


def perf_table(result: TranscriptionResult | None, llm_line: str) -> str:
    lines = ["| Metric | Value |", "| --- | --- |"]
    if result is not None:
        o = result.options
        mode = f"batched (batch {o['batch_size']})" if o.get("batch_size") else "sequential"
        lines += [
            f"| Whisper model | {o.get('model')} · {o.get('compute_type')} · {o.get('device')} (runs on this machine) |",
            f"| Decoding | {mode}, beam {o.get('beam_size')}, VAD {'on' if o.get('vad_filter') else 'off'} |",
            f"| Audio length | {result.duration:.1f} s |",
            f"| Speech after VAD | {result.duration_after_vad:.1f} s (silence removed: {result.silence_removed:.1f} s) |",
            f"| Transcription time | {result.asr_seconds:.2f} s |",
            f"| Real-time factor | {result.rtf:.3f} (lower is faster; {1 / result.rtf:.1f}× real time) |"
            if result.rtf
            else "| Real-time factor | - |",
            f"| Segments | {len(result.segments)} · language {result.language} ({result.language_probability:.0%}) |",
        ]
    lines.append(f"| LLM | {llm_line} |")
    return "\n".join(lines)


def _write_tmp(content: str, suffix: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False, encoding="utf-8") as f:
        f.write(content)
    return f.name


def analyse_transcript(transcript: str):
    if not transcript.strip():
        raise gr.Error("Transcript is empty.")
    t0 = time.perf_counter()
    summary = copilot().run_task("summarize", transcript=transcript)
    items = copilot().run_task("extract_action_items", transcript=transcript)
    llm_s = time.perf_counter() - t0
    llm_line = (
        f"{summary.provider}/{summary.model} · {llm_s:.1f} s · "
        f"{summary.input_tokens + items.input_tokens} in / {summary.output_tokens + items.output_tokens} out tokens"
    )
    return summary.text, format_items(items.structured), llm_line


def run_text(transcript: str):
    summary, items, llm_line = analyse_transcript(transcript)
    return summary, items, perf_table(None, llm_line)


def run_audio(audio_path: str | None, vad: bool, mode: str, batch_size: int, beam_size: int):
    if not audio_path:
        raise gr.Error("Record or upload an audio file first.")
    dur = audio_seconds(audio_path)
    if dur > MAX_AUDIO_SECONDS:
        raise gr.Error(f"Audio is {dur / 60:.1f} min; this demo accepts up to {MAX_AUDIO_SECONDS // 60} min.")
    result = get_asr().transcribe(
        audio_path,
        vad_filter=vad,
        batch_size=int(batch_size) if mode == "Batched" else 0,
        beam_size=int(beam_size),
    )
    if result.text:
        summary, items, llm_line = analyse_transcript(result.text)
    else:
        summary, items, llm_line = "_No speech detected, nothing to summarise._", [], "not called"
    raw = to_json(result)
    return (
        transcript_html(result),
        summary,
        items,
        perf_table(result, llm_line),
        raw,
        [_write_tmp(to_srt(result), ".srt"), _write_tmp(raw, ".json")],
    )


def build_demo() -> gr.Blocks:
    s = get_settings()
    with gr.Blocks(title="asrserve - meeting audio to summary and action items") as demo:
        gr.Markdown(
            "# Meeting audio → timestamped transcript → summary + action items\n"
            f"Speech recognition runs **on this machine** with faster-whisper (`{s.asr_model_size}`, int8, CPU); "
            "the summary and action items come from an LLM (Groq). "
            "[Code and eval harness on GitHub](https://github.com/hemanthpadala03/speech-asr-deploy). "
            "Please don't upload confidential audio: transcripts are sent to an external LLM API."
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=2):
                with gr.Tab("From audio"):
                    audio = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        label=f"Record or upload (max {MAX_AUDIO_SECONDS // 60} min)",
                    )
                    with gr.Accordion("Whisper settings", open=False):
                        vad = gr.Checkbox(value=s.asr_vad_filter, label="Skip silence (voice activity detection)")
                        mode = gr.Radio(["Sequential", "Batched"], value="Batched" if s.asr_batch_size else "Sequential",
                                        label="Decoding mode")
                        batch = gr.Slider(2, 16, value=s.asr_batch_size or 8, step=1, label="Batch size (batched mode)")
                        beam = gr.Slider(1, 5, value=s.asr_beam_size, step=1, label="Beam size (1 = fastest)")
                    go = gr.Button("Transcribe and analyse", variant="primary")
                with gr.Tab("From a sample transcript"):
                    sample = gr.Textbox(value=SAMPLE_TRANSCRIPT, label="Sample meeting transcript (editable)", lines=12)
                    go_text = gr.Button("Analyse transcript", variant="primary")
            with gr.Column(scale=3):
                with gr.Tab("Transcript"):
                    transcript = gr.HTML("<p><em>The timestamped transcript appears here.</em></p>")
                with gr.Tab("Summary"):
                    summary = gr.Markdown()
                with gr.Tab("Action items"):
                    items = gr.Dataframe(headers=["Task", "Owner", "Due", "Confidence"], wrap=True)
                with gr.Tab("Performance"):
                    perf = gr.Markdown()
                with gr.Tab("Raw Whisper output"):
                    raw = gr.Code(language="json", label="Exactly what the model returned (segments, timings, options)")
                files = gr.File(label="Downloads: subtitles (.srt) and raw output (.json)", file_count="multiple", height=110)

        go.click(
            run_audio,
            inputs=[audio, vad, mode, batch, beam],
            outputs=[transcript, summary, items, perf, raw, files],
            concurrency_limit=1,
        )
        go_text.click(run_text, inputs=sample, outputs=[summary, items, perf], concurrency_limit=2)
    demo.queue(max_size=10)
    return demo

---
title: asrserve - Meeting Audio to Action Items
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: faster-whisper ASR + LLM summary and action items
---

# asrserve demo

Record or upload a short meeting clip (up to 5 minutes). The app transcribes it with
faster-whisper (int8, CPU), then an LLM (Groq free tier) writes a decision-focused
summary and extracts structured action items (owner, due date, confidence).

Code, tests and the prompt eval harness: https://github.com/hemanthpadala03/speech-asr-deploy

Needs one Space secret: `GROQ_API_KEY`.

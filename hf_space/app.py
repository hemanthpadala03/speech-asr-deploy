"""Hugging Face Space entry point: the UI itself lives in asrserve.ui."""

import os

os.environ.setdefault("LLM_PROVIDER", "groq")
os.environ.setdefault("ASR_MODEL_SIZE", "base")  # "small" is more accurate but slower on CPU

from asrserve.ui import CSS, THEME, build_demo

build_demo().launch(theme=THEME, css=CSS)

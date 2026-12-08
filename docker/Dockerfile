FROM python:3.11-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY src ./src

# rag = fastembed (hybrid retrieval). The old Gradio demo (ui extra) is left out to keep the image small.
# diarization = sherpa-onnx speaker labels (ONNX, no torch).
RUN pip install --no-cache-dir ".[rag,diarization]"

# Bake the models into the image so a cold start doesn't download anything:
# Whisper base (int8, ~75 MB), the bge-small embedding model (ONNX, ~130 MB) and the
# diarization models (pyannote segmentation, 6 MB, + the configured speaker-embedding model).
ENV FASTEMBED_CACHE_PATH=/app/models/fastembed
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')" \
 && python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" \
 && DIARIZATION_MODELS_DIR=/app/models/diarization python -c "from asrserve.diarization.service import get_diarizer; get_diarizer()"

ENV ASR_MODEL_SIZE=base \
    LLM_PROVIDER=groq \
    PORT=8000 \
    ASR_DEVICE=cpu \
    ASR_COMPUTE_TYPE=int8 \
    MEETINGS_DIR=/data/meetings \
    DIARIZATION_MODELS_DIR=/app/models/diarization \
    PYTHONUNBUFFERED=1

RUN mkdir -p /data/meetings
VOLUME ["/data"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:' + __import__('os').environ.get('PORT', '8000') + '/health')" || exit 1

# Web app at /, API docs at /docs. Cloud Run sets PORT=8080; locally it stays 8000.
CMD uvicorn asrserve.api.serve:app --host 0.0.0.0 --port ${PORT}

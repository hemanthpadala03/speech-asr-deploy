from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: Literal["openai", "anthropic", "groq"] = "openai"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-haiku-4-5-20251001"

    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"

    asr_model_size: str = "small"
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_vad_filter: bool = True  # skip silence before decoding
    asr_batch_size: int = 0  # 0 = sequential decoding; >0 = batched pipeline
    asr_beam_size: int = 5
    asr_cpu_threads: int = 0  # 0 = let CTranslate2 decide
    # Sizes users may pick in the web app (comma-separated). Trim this on small servers.
    asr_allowed_models: str = "tiny,base,small,medium,large-v3-turbo"

    # Meeting memory + agent
    meetings_dir: str = "data/meetings"  # one JSON file per meeting
    embedding_model: str = "BAAI/bge-small-en-v1.5"  # fastembed (ONNX, CPU); keyword-only if not installed
    use_embeddings: bool = True
    agent_model: str | None = None  # model for the agent loop; defaults to the provider's model
    # Used when the main model hits its tokens-per-minute limit (Groq limits are per model). Empty = no fallback.
    agent_fallback_model: str | None = "openai/gpt-oss-20b"
    agent_max_steps: int = 6  # tool-call rounds before the agent must answer
    max_upload_mb: int = 25
    # Public-demo protection (0 = off). Counted per client IP over a rolling hour.
    max_audio_minutes: float = 0  # reject longer recordings before transcribing
    uploads_per_hour: int = 0
    questions_per_hour: int = 0
    keep_audio: bool = True  # store uploaded audio so playback works after a reload


@lru_cache
def get_settings() -> Settings:
    return Settings()

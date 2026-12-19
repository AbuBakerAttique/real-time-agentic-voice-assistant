"""Central configuration. Override any value with a VOICEAGENT_* environment variable."""

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VOICEAGENT_", env_file=".env", extra="ignore")

    models_dir: Path = PROJECT_ROOT / "models"

    llm_model: str = "qwen3-4b-instruct-4bit"
    llm_adapter: Path | None = None  # folder with trained LoRA weights; None: original model
    # Also the newer tools, the long-term memory and saved conversations. The published results do
    # not cover them.
    all_tools: bool = False
    mcp_servers: Path | None = None  # JSON file with other programs whose tools to use
    stt_model: str = "parakeet-tdt-0.6b-v2"  # or "whisper-small"
    tts_model: str = "kokoro-82m"
    tts_voice: str = "af_heart"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    max_tokens: int = 256
    temperature: float = 0.7
    history_turns: int = 12
    prompt_cache: bool = True  # reuse the KV cache of earlier turns

    web_port: int = 8765  # of `voiceagent --web`, on this computer only

    input_device: int | str | None = None  # None: system default microphone

    vad_threshold: float = 0.5
    end_silence_ms: int = 700
    min_speech_ms: int = 250
    pre_roll_ms: int = 300
    max_utterance_s: float = 30.0
    # Ignore speech this much quieter than the user's recent turns. 0 turns it off.
    # 12 dB ignored 0 of 800 read and 4 of 533 conversational clips of the same speaker.
    background_margin_db: float = 12.0

    # Let the user interrupt by speaking. Only with headphones: through loudspeakers the assistant
    # would hear itself. This much speech is needed, so that a cough does not interrupt.
    barge_in: bool = False
    # With 200 ms, the slow case (p95) took 320 ms to stop; see benchmarks/stop_time.py.
    barge_in_ms: int = 160

    def model_path(self, name: str) -> Path:
        path = self.models_dir / name
        if not path.exists():
            raise FileNotFoundError(
                f"Model '{name}' not found at {path}. Run: uv run python scripts/download_models.py"
            )
        return path


def enforce_offline() -> None:
    """Block network access by model libraries. Call before importing them."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    # LangSmith reads four names, and any of the V2 ones wins over LANGSMITH_TRACING.
    for prefix in ("LANGSMITH", "LANGCHAIN"):
        os.environ[f"{prefix}_TRACING"] = "false"
        os.environ[f"{prefix}_TRACING_V2"] = "false"

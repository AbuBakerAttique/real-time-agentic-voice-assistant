"""Speech-to-text with Whisper. Batch only: Whisper is not a streaming model."""

import numpy as np

from voiceagent.core.settings import Settings


class WhisperSTT:
    sample_rate = 16_000

    def __init__(self, settings: Settings | None = None):
        settings = settings or Settings()
        self.model_path = str(settings.model_path(settings.stt_model))

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe mono float32 audio at 16 kHz."""
        import mlx_whisper

        result = mlx_whisper.transcribe(
            audio.astype(np.float32),
            path_or_hf_repo=self.model_path,
            language="en",
            condition_on_previous_text=False,
        )
        return result["text"].strip()

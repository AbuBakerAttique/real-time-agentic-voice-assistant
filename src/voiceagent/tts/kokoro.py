"""Text-to-speech with Kokoro."""

import numpy as np

from voiceagent.core.settings import Settings


class KokoroTTS:
    sample_rate = 24_000

    def __init__(self, settings: Settings | None = None):
        from mlx_audio.tts.utils import load

        self.settings = settings or Settings()
        self.model = load(self.settings.model_path(self.settings.tts_model))

    def synthesize(self, text: str) -> np.ndarray:
        """Return mono float32 audio. This is batch synthesis of one piece of text."""
        chunks = [
            np.asarray(result.audio, dtype=np.float32)
            for result in self.model.generate(text, voice=self.settings.tts_voice)
        ]
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

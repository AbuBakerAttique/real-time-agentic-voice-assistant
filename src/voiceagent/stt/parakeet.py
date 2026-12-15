"""Speech-to-text with NVIDIA Parakeet TDT 0.6B v2 (English), the alternative to Whisper.

Same interface as WhisperSTT, and also batch: one finished utterance at a time.
Whisper is an encoder-decoder that writes text like a small language model, which is why
it can invent fluent sentences on noise. Parakeet is a transducer: it steps through the
audio and emits a token or nothing, so its output is tied more closely to the sound.
"""

import time

import numpy as np

from voiceagent.core.settings import Settings
from voiceagent.stt.whisper import Transcript


class ParakeetSTT:
    sample_rate = 16_000

    def __init__(self, settings: Settings | None = None):
        from mlx_audio.stt.utils import load_model

        settings = settings or Settings()
        self.model = load_model(settings.model_path("parakeet-tdt-0.6b-v2"))

    def warm_up(self) -> None:
        self.transcribe(np.zeros(self.sample_rate, dtype=np.float32))

    def transcribe(self, audio: np.ndarray) -> str:
        return self.transcribe_detailed(audio).text

    def transcribe_detailed(self, audio: np.ndarray) -> Transcript:
        """Transcribe mono float32 audio at 16 kHz.

        Parakeet has no equivalent of Whisper's two confidence signals, so neutral values
        are returned and only the "empty" rule of the hallucination filter can apply.
        """
        import mlx.core as mx

        start = time.perf_counter()
        text = self.model.generate(mx.array(audio.astype(np.float32))).text.strip()
        return Transcript(
            text=text,
            no_speech_prob=0.0,
            avg_logprob=0.0,
            audio_s=len(audio) / self.sample_rate,
            processing_s=time.perf_counter() - start,
        )

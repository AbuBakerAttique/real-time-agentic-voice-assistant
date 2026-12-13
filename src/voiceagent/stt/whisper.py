"""Speech-to-text with Whisper. Batch only: Whisper is not a streaming model.

The endpointer hands Whisper one finished utterance at a time, so the user waits for
Whisper only after they stop speaking. That is why transcription speed matters more
than the length of the utterance.
"""

import time
from dataclasses import dataclass

import numpy as np

from voiceagent.core.settings import Settings


@dataclass(frozen=True)
class Transcript:
    text: str
    # Whisper's own confidence signals, averaged over segments:
    # no_speech_prob: probability that the audio held no speech at all.
    # avg_logprob: average log-probability of the decoded tokens (closer to 0 = surer).
    no_speech_prob: float
    avg_logprob: float
    audio_s: float
    processing_s: float

    @property
    def real_time_factor(self) -> float:
        """Processing time divided by audio length. Below 1 is faster than real time."""
        return self.processing_s / self.audio_s if self.audio_s else 0.0


def to_transcript(result: dict, audio_s: float, processing_s: float) -> Transcript:
    segments = result.get("segments") or []
    if segments:
        no_speech = float(np.mean([s["no_speech_prob"] for s in segments]))
        logprob = float(np.mean([s["avg_logprob"] for s in segments]))
    else:  # Whisper skipped every window as silence
        no_speech, logprob = 1.0, 0.0
    return Transcript(
        text=result.get("text", "").strip(),
        no_speech_prob=no_speech,
        avg_logprob=logprob,
        audio_s=audio_s,
        processing_s=processing_s,
    )


class WhisperSTT:
    sample_rate = 16_000

    def __init__(self, settings: Settings | None = None):
        settings = settings or Settings()
        self.model_path = str(settings.model_path(settings.stt_model))

    def warm_up(self) -> None:
        """Load the weights and compile the kernels now, not on the user's first turn."""
        self.transcribe(np.zeros(self.sample_rate, dtype=np.float32))

    def transcribe(self, audio: np.ndarray) -> str:
        return self.transcribe_detailed(audio).text

    def transcribe_detailed(self, audio: np.ndarray) -> Transcript:
        """Transcribe mono float32 audio at 16 kHz."""
        import mlx_whisper

        start = time.perf_counter()
        result = mlx_whisper.transcribe(
            audio.astype(np.float32),
            path_or_hf_repo=self.model_path,
            language="en",
            # Each utterance is independent. Conditioning on earlier text lets one
            # mistake or hallucination repeat itself in later turns.
            condition_on_previous_text=False,
        )
        return to_transcript(result, len(audio) / self.sample_rate, time.perf_counter() - start)

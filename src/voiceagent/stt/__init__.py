"""Speech-to-text. Every model has the same interface: warm_up, transcribe and
transcribe_detailed, which take one finished utterance."""

from voiceagent.core.settings import Settings

PARAKEET = "parakeet-tdt-0.6b-v2"
WHISPER = "whisper-small"


def load_stt(settings: Settings):
    """Load the model named by `settings.stt_model`."""
    if settings.stt_model == PARAKEET:
        from voiceagent.stt.parakeet import ParakeetSTT

        return ParakeetSTT(settings)
    if settings.stt_model == WHISPER:
        from voiceagent.stt.whisper import WhisperSTT

        return WhisperSTT(settings)
    raise ValueError(f"Unknown stt_model {settings.stt_model!r}: use {PARAKEET} or {WHISPER}")

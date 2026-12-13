"""Real Silero VAD, endpointer and Whisper on synthetic speech surrounded by silence."""

import numpy as np
import pytest

from voiceagent.core.settings import Settings, enforce_offline

enforce_offline()

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(
        not all(
            (Settings().models_dir / name).exists()
            for name in ("kokoro-82m", "silero-vad", "whisper-small")
        ),
        reason="model weights not downloaded",
    ),
]


def endpoint(audio: np.ndarray) -> list:
    from voiceagent.vad.endpointer import Endpointer
    from voiceagent.vad.silero import SileroVAD

    vad = SileroVAD()
    ep = Endpointer.from_settings(Settings(), frame_size=vad.frame_size)
    n = vad.frame_size
    events = []
    for i in range(0, len(audio) - n + 1, n):
        frame = audio[i : i + n]
        event = ep.push(frame, vad.probability(frame))
        if event is not None:
            events.append(event)
    return events


@pytest.fixture(scope="module")
def sentence() -> np.ndarray:
    from voiceagent.audio.resample import resample
    from voiceagent.tts.kokoro import KokoroTTS

    tts = KokoroTTS()
    audio = tts.synthesize("What is the weather like in London tomorrow?")
    return resample(audio, tts.sample_rate, 16_000)


def test_one_utterance_from_speech_between_silences(sentence):
    from voiceagent.vad.endpointer import Utterance

    rng = np.random.default_rng(0)
    silence = (rng.standard_normal(32_000) * 0.002).astype(np.float32)  # 2 s faint noise
    audio = np.concatenate([silence, sentence, silence])

    utterances = [e for e in endpoint(audio) if isinstance(e, Utterance)]
    assert len(utterances) == 1
    # Kokoro pads its output with silence, so measure the audible part of the sentence.
    loud = np.flatnonzero(np.abs(sentence) > 0.02)
    speech_s = (loud[-1] - loud[0]) / 16_000
    # The utterance holds the speech plus pre-roll and a short tail, but not the 4 s of
    # silence around it.
    assert speech_s < utterances[0].duration_s < speech_s + 0.6


def test_noise_alone_gives_nothing():
    rng = np.random.default_rng(1)
    noise = (rng.standard_normal(16_000 * 10) * 0.02).astype(np.float32)
    assert endpoint(noise) == []


def test_utterance_transcribes_and_passes_the_filter(sentence):
    from voiceagent.stt.filters import rejection_reason
    from voiceagent.stt.whisper import WhisperSTT
    from voiceagent.vad.endpointer import Utterance

    silence = np.zeros(16_000, dtype=np.float32)
    (utterance,) = [
        e
        for e in endpoint(np.concatenate([silence, sentence, silence]))
        if isinstance(e, Utterance)
    ]
    t = WhisperSTT().transcribe_detailed(utterance.audio)
    assert "weather" in t.text.lower() and "london" in t.text.lower()
    assert rejection_reason(t) is None


def test_whisper_on_noise_is_rejected():
    from voiceagent.stt.filters import rejection_reason
    from voiceagent.stt.whisper import WhisperSTT

    rng = np.random.default_rng(2)
    noise = (rng.standard_normal(16_000 * 2) * 0.02).astype(np.float32)
    assert rejection_reason(WhisperSTT().transcribe_detailed(noise)) is not None

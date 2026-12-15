import numpy as np
import pytest

from voiceagent.pipeline.assistant import VoiceAssistant
from voiceagent.vad.endpointer import Utterance
from voiceagent.vad.loudness import LoudnessGate, speech_level


def tone(level_db: float, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(16_000 * seconds)) / 16_000
    return (10 ** (level_db / 20) * np.sqrt(2) * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_level_is_measured_in_db_and_ignores_pauses():
    assert speech_level(tone(-25)) == pytest.approx(-25, abs=0.2)
    with_pause = np.concatenate([tone(-25), np.zeros(16_000, dtype=np.float32)])
    assert speech_level(with_pause) == pytest.approx(-25, abs=0.2)
    assert speech_level(np.zeros(16_000, dtype=np.float32)) < -100
    assert speech_level(np.zeros(10, dtype=np.float32)) < -100


def test_only_speech_far_below_the_user_is_too_quiet():
    gate = LoudnessGate(margin_db=12)
    assert not gate.too_quiet(-60)  # nothing to compare with yet
    gate.learn(-25)
    assert not gate.too_quiet(-36)
    assert gate.too_quiet(-38)


def test_user_takes_over_when_a_background_voice_was_answered_first():
    gate = LoudnessGate(margin_db=12)
    gate.learn(-45)
    assert not gate.too_quiet(-25)
    gate.learn(-25)
    assert gate.too_quiet(-45)


def test_one_shout_after_normal_turns_does_not_lock_the_user_out():
    gate = LoudnessGate(margin_db=12)
    for level in (-25, -25, -25, -25, -10):
        gate.learn(level)
    assert not gate.too_quiet(-27)


def test_margin_zero_turns_the_check_off():
    gate = LoudnessGate(margin_db=0)
    gate.learn(-10)
    assert not gate.too_quiet(-80)


async def test_assistant_ignores_background_voice_before_transcribing_it():
    from test_assistant import FakeLLM, FakeSpeaker, FakeSTT, FakeTTS

    from voiceagent.llm.conversation import Conversation

    stt = FakeSTT(["first question", "second question"])
    assistant = VoiceAssistant(
        stt, FakeLLM(), FakeTTS(), FakeSpeaker(), Conversation("s"), loudness=LoudnessGate(12)
    )
    levels = (-25, -45, -27)
    records = [await assistant.handle_utterance(Utterance(tone(x), 16_000)) for x in levels]
    assert [r.answered for r in records] == [True, False, True]
    assert "background" in records[1].ignored
    assert stt.calls == 2
    assert len(assistant.conversation.turns) == 2

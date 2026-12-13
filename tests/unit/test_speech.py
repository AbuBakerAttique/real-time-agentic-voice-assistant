"""LLM -> chunker -> TTS -> speaker, with fakes for the models and the sound card."""

import numpy as np
import pytest

from voiceagent.llm.conversation import Conversation
from voiceagent.pipeline.speech import respond_aloud


class FakeLLM:
    def __init__(self, text: str):
        self.text = text

    def stream(self, messages):
        yield from (self.text[i : i + 4] for i in range(0, len(self.text), 4))


class FakeTTS:
    def __init__(self, fail_on: str | None = None):
        self.fail_on = fail_on
        self.spoken = []

    def synthesize(self, text: str) -> np.ndarray:
        if text == self.fail_on:
            raise RuntimeError("TTS crashed")
        self.spoken.append(text)
        return np.ones(len(text), dtype=np.float32)


class FakeSpeaker:
    def __init__(self):
        self.played = []
        self.stopped = False

    def play(self, audio):
        self.played.append(len(audio))

    def stop(self):
        self.stopped = True

    async def drained(self):
        pass


async def test_reply_is_spoken_sentence_by_sentence():
    tts, speaker, conversation = FakeTTS(), FakeSpeaker(), Conversation("s")
    stats = await respond_aloud(
        FakeLLM("Paris is the capital. It has 2.2 million people."),
        tts,
        speaker,
        conversation,
        "Tell me about Paris",
    )
    assert tts.spoken == ["Paris is the capital.", "It has 2.2 million people."]
    assert speaker.played == [21, 26]
    assert stats.sentences == 2 and stats.first_audio_s >= stats.first_sentence_s > 0
    assert conversation.turns[0][1] == "Paris is the capital. It has 2.2 million people."


async def test_tts_failure_stops_playback_and_reaches_caller():
    tts, speaker = FakeTTS(fail_on="Second one."), FakeSpeaker()
    with pytest.raises(ExceptionGroup) as info:
        await respond_aloud(FakeLLM("First one. Second one."), tts, speaker, Conversation("s"), "q")
    assert info.group_contains(RuntimeError, match="TTS crashed")
    assert speaker.stopped


async def test_single_sentence_reply_records_first_sentence_time():
    stats = await respond_aloud(
        FakeLLM("Paris."), FakeTTS(), FakeSpeaker(), Conversation("s"), "Capital of France?"
    )
    assert stats.first_sentence_s > 0

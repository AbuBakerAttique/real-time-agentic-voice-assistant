"""Interrupting the assistant by speaking, with fake models, microphone and speaker."""

import asyncio
import time

import numpy as np
import pytest
from test_agent import NOTE, SUM, ScriptedLLM
from test_assistant import FakeSTT, FakeTTS
from test_voice_approval import LevelVAD

from voiceagent.agent.graph import Agent
from voiceagent.llm.conversation import Conversation
from voiceagent.memory.notes import NoteStore
from voiceagent.pipeline.assistant import State, VoiceAssistant, is_echo
from voiceagent.pipeline.speech import heard_text
from voiceagent.tools import default_registry
from voiceagent.vad.endpointer import Endpointer
from voiceagent.vad.loudness import LoudnessGate

SPEAKING, SILENT = 1.0, 0.0


class SlowSpeaker:
    """Plays only when the test says so. `finish` plays everything at once."""

    def __init__(self, finish=False):
        self.played_samples = 0
        self.queued = 0
        self.finish = finish
        self.stopped = 0

    def play(self, audio):
        self.queued += len(audio)
        if self.finish:
            self.played_samples = self.queued

    def stop(self):
        self.stopped += 1
        self.queued = self.played_samples

    async def drained(self):
        while self.played_samples < self.queued:  # noqa: ASYNC110
            await asyncio.sleep(0.001)


class LiveMic:
    """The test decides at any moment what the microphone hears."""

    def __init__(self):
        self.level = SILENT

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(0.0005)
        return np.full(512, self.level, dtype=np.float32)


class Talk:
    def __init__(self, tmp_path, heard, replies, barge_in_ms=200, finish=False, loudness=None):
        self.llm = ScriptedLLM(*replies)
        self.speaker = SlowSpeaker(finish)
        self.states = []
        self.notes = NoteStore(tmp_path / "n.db")
        self.assistant = VoiceAssistant(
            FakeSTT(heard),
            Agent(self.llm, default_registry(database=tmp_path / "n.db")),
            FakeTTS(),  # 10 samples for every sentence
            self.speaker,
            Conversation("system"),
            loudness=loudness,
            barge_in_ms=barge_in_ms,
            on_state=self.states.append,
        )
        self.mic = LiveMic()

    async def __aenter__(self):
        self.task = asyncio.create_task(self.assistant.run(self.mic, LevelVAD(), Endpointer()))
        return self

    async def __aexit__(self, *error):
        self.task.cancel()
        async with asyncio.timeout(5):
            with pytest.raises(asyncio.CancelledError):
                await self.task

    async def until(self, condition):
        async with asyncio.timeout(5):
            while not condition():
                assert not self.task.done()
                await asyncio.sleep(0.0005)

    async def say(self, until=None, level=SPEAKING):
        """Speak a short sentence, and if `until` is given, first wait for that to happen."""
        self.mic.level = level
        if until is not None:
            await self.until(until)
        await asyncio.sleep(0.03)  # more than the 250 ms that count as speech
        self.mic.level = SILENT

    async def speaking(self, sentences):
        await self.until(
            lambda: self.speaker.queued - self.speaker.played_samples >= sentences * 10
        )

    @property
    def turns(self):
        return self.assistant.turns


THREE = "One two three four five. Six seven. Eight nine."


async def test_speaking_stops_the_reply_and_becomes_the_next_turn(tmp_path):
    async with Talk(tmp_path, ["tell me", "stop, why"], [THREE, "Because."]) as talk:
        await talk.say()
        await talk.speaking(3)
        talk.speaker.played_samples = 16  # the first sentence and half of the second
        await talk.say(until=lambda: talk.speaker.stopped)
        talk.speaker.finish = True
        await talk.until(lambda: len(talk.turns) == 2)
        history = talk.assistant.conversation
    first, second = talk.turns
    assert first.interrupted and not first.answered
    assert first.reply == "One two three four five. Six"
    assert second.answered and second.user_text == "stop, why"
    assert history.turns == [("tell me", first.reply), ("stop, why", "Because.")]
    assert "Eight nine" not in str(talk.llm.prompts[1])  # never heard, so never said


async def test_without_the_setting_speech_does_not_interrupt(tmp_path):
    async with Talk(tmp_path, ["tell me"], [THREE], barge_in_ms=None) as talk:
        await talk.say()
        await talk.speaking(3)
        await talk.say()
        await asyncio.sleep(0.05)
        assert not talk.speaker.stopped
        talk.speaker.played_samples = talk.speaker.queued
        await talk.until(lambda: talk.turns)
    assert talk.turns[0].answered


async def test_a_short_sound_or_a_quiet_voice_does_not_interrupt(tmp_path):
    gate = LoudnessGate(12.0)
    async with Talk(tmp_path, ["tell me"], [THREE], loudness=gate) as talk:
        await talk.say()
        await talk.speaking(3)
        endpointer_frames = 3  # about 100 ms
        talk.mic.level = SPEAKING
        for _ in range(endpointer_frames):
            await asyncio.sleep(0.0005)
        talk.mic.level = SILENT
        await asyncio.sleep(0.05)
        await talk.say(level=0.1)  # 20 dB quieter than the user
        await asyncio.sleep(0.05)
        assert not talk.speaker.stopped
        talk.speaker.played_samples = talk.speaker.queued
        await talk.until(lambda: talk.turns)
    assert talk.turns[0].answered


async def test_going_on_before_the_answer_makes_one_question(tmp_path):
    class ThinkingLLM(ScriptedLLM):
        stopped = False

        def stream(self, messages, tools=None):
            self.prompts.append(messages)
            if len(self.prompts) > 1:
                yield "Sunny."
                return
            try:
                while True:
                    time.sleep(0.001)
                    yield " "
            finally:
                self.stopped = True

    talk = Talk(tmp_path, ["what is the weather", "in Paris"], ["x"], finish=True)
    talk.llm = talk.assistant.llm.llm = ThinkingLLM("x")
    async with talk:
        await talk.say()
        await talk.until(lambda: talk.llm.prompts)
        await talk.say(until=lambda: talk.speaker.stopped)
        await talk.until(lambda: len(talk.turns) == 2)
    assert talk.llm.stopped  # the first generation really ended
    assert talk.llm.prompts[1][-1]["content"] == "what is the weather in Paris"
    assert talk.assistant.conversation.turns == [("what is the weather in Paris", "Sunny.")]


async def test_finished_tool_calls_stay_in_the_history(tmp_path):
    async with Talk(tmp_path, ["how much"], [SUM, "It is 17907."]) as talk:
        await talk.say()
        await talk.speaking(1)
        await talk.say(until=lambda: talk.speaker.stopped)
        await talk.until(lambda: talk.turns)
        messages = talk.assistant.conversation.messages_for("next")
    assert [m["role"] for m in messages] == [
        "system", "user", "assistant", "tool", "user",
    ]  # fmt: skip
    assert "17907" in messages[3]["content"]


async def test_speaking_over_a_question_is_no_answer_and_does_not_interrupt(tmp_path):
    async with Talk(tmp_path, ["note to call Sam", "No."], [NOTE, "Okay."]) as talk:
        await talk.say()
        await talk.speaking(1)  # "Save this note?" has not been played to the end
        await talk.say()
        await asyncio.sleep(0.05)
        assert not talk.speaker.stopped and talk.notes.all() == []
        talk.speaker.finish = True
        talk.speaker.played_samples = talk.speaker.queued
        await talk.until(lambda: talk.assistant.state is State.CONFIRMING)
        await talk.say()
        await talk.until(lambda: talk.turns)
    assert talk.turns[0].reply == "Okay." and talk.notes.all() == []


async def test_hearing_itself_does_not_start_a_loop(tmp_path, caplog):
    """What happened in the first real try-out, through the loudspeakers."""
    heard = ["Hello?", "Hello.", "and now?"]
    async with Talk(tmp_path, heard, ["Hello, I'm here if you need me.", "Yes."]) as talk:
        await talk.say()
        await talk.speaking(1)
        await talk.say(until=lambda: talk.speaker.stopped)  # its own voice
        await talk.until(lambda: len(talk.turns) == 2)
        assert talk.turns[1].ignored == "the assistant's own voice"
        assert len(talk.llm.prompts) == 1  # not answered
        assert talk.assistant.barge_in_ms is None and "Use headphones" in caplog.text
        talk.speaker.finish = True
        await talk.say()  # the conversation goes on, without interrupting
        await talk.until(lambda: len(talk.turns) == 3)
    assert talk.turns[2].answered


@pytest.mark.parametrize(
    ("heard", "said", "expected"),
    [
        ("Hello.", "Hello, I'm here if you need me.", True),
        ("here if you need", "Hello, I'm here if you need me.", True),
        ("Stop, why is that?", "Berlin is the capital of Germany.", False),
        ("why is Berlin big", "Berlin is the capital of Germany.", False),
        ("Hello.", "", False),
        ("", "Hello.", False),
    ],
)
def test_is_echo(heard, said, expected):
    assert is_echo(heard, said) is expected


async def test_stopping_the_program_while_interrupting(tmp_path):
    async with Talk(tmp_path, ["tell me", "more"], [THREE]) as talk:
        await talk.say()
        await talk.speaking(3)
        await talk.say(until=lambda: talk.speaker.stopped)
    # leaving the block cancels the loop and fails if it hangs


@pytest.mark.parametrize(
    ("played", "expected"),
    [
        (0, ""),
        (49, "One"),
        (100, "One two."),
        (120, "One two."),  # inside the question, which is not part of the reply
        (200, "One two. Three"),
        (999, "One two. Three"),
    ],
)
def test_heard_text(played, expected):
    queued = [("One two.", 100), ("", 50), ("Three", 50)]
    if played == 49:
        queued[0] = ("One two.", 98)
    assert heard_text(queued, played) == expected


def test_endpointer_counts_voiced_time_of_the_current_utterance():
    endpointer = Endpointer()
    frame = np.ones(512, dtype=np.float32)
    for probability in (0.1, 0.9, 0.1, 0.9):
        endpointer.push(frame, probability)
    assert endpointer.voiced_ms == 64 and len(endpointer.audio_so_far) == 3 * 512
    for _ in range(30):
        endpointer.push(frame, 0.0)
    assert endpointer.voiced_ms == 0 and len(endpointer.audio_so_far) == 0

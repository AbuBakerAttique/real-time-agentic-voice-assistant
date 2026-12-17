"""Approving a tool call by voice: the whole loop with fake models and a fake microphone."""

import asyncio

import numpy as np
import pytest
from test_agent import NOTE, SUM, ScriptedLLM
from test_assistant import (
    FakeMic,
    FakeSpeaker,
    FakeSTT,
    FakeTTS,
    FakeVAD,
    run_loop,
    speech_then_pause,
)

from voiceagent.agent.graph import Agent
from voiceagent.llm.conversation import Conversation
from voiceagent.memory.notes import NoteStore
from voiceagent.pipeline import assistant as assistant_module
from voiceagent.pipeline.assistant import State, VoiceAssistant
from voiceagent.tools import default_registry
from voiceagent.vad.endpointer import Endpointer
from voiceagent.vad.loudness import LoudnessGate


class AttentiveMic(FakeMic):
    """The user speaks only when the assistant is listening, like a real user."""

    def __init__(self, utterances):
        super().__init__([])
        self.utterances = list(utterances)  # one list of frames each
        self.assistant = None

    async def __anext__(self):
        if not self.frames:
            await asyncio.sleep(0.001)
            if self.utterances and self.assistant.state in (State.LISTENING, State.CONFIRMING):
                self.frames = self.utterances.pop(0)
            else:
                return np.zeros(512, dtype=np.float32)
        return self.frames.pop(0)


def speech(level=1.0):
    return [np.full(512, level * v, dtype=np.float32) for v in speech_then_pause()]


class LevelVAD(FakeVAD):
    def probability(self, frame):
        return float(frame[0] > 0)


async def converse(tmp_path, heard, replies, levels=None, loudness=None, tts=None, turns=1):
    """Run a conversation and return (assistant, spoken and heard text, states, notes)."""
    texts, states = [], []
    agent = Agent(ScriptedLLM(*replies), default_registry(database=tmp_path / "n.db"))
    assistant = VoiceAssistant(
        FakeSTT(heard),
        agent,
        tts or FakeTTS(),
        FakeSpeaker(),
        Conversation("system"),
        loudness=loudness,
        on_state=states.append,
        on_text=lambda who, text: texts.append((who, text)),
    )
    mic = AttentiveMic([speech(level) for level in levels or [1.0] * len(heard)])
    mic.assistant = assistant
    task = asyncio.create_task(assistant.run(mic, LevelVAD(), Endpointer()))
    async with asyncio.timeout(10):
        while len(assistant.turns) < turns or assistant.state != State.LISTENING:
            assert not task.done()
            await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return assistant, texts, states, NoteStore(tmp_path / "n.db").all()


QUESTION = [("assistant", "Save this note?"), ("assistant", '"Call Sam" Yes or no?')]


async def test_spoken_yes_saves_the_note(tmp_path):
    assistant, texts, states, notes = await converse(
        tmp_path, ["note to call Sam", "Yes."], [f"One moment. {NOTE}", "Saved."]
    )
    assert notes == [(1, "Call Sam")]
    assert texts == [
        ("you", "note to call Sam"),
        ("assistant", "One moment."),
        *QUESTION,
        ("you", "Yes."),
        ("assistant", "Saved."),
    ]
    assert states == [
        State.LISTENING,
        State.THINKING,
        State.SPEAKING,
        State.CONFIRMING,
        State.THINKING,
        State.SPEAKING,
        State.LISTENING,
    ]
    assert assistant.turns[0].reply.split() == ["One", "moment.", "Saved."]


async def test_spoken_no_saves_nothing_and_the_conversation_goes_on(tmp_path):
    assistant, _, _, notes = await converse(
        tmp_path, ["note", "No.", "hello"], [NOTE, "Okay, not saved.", "Hi."], turns=2
    )
    assert notes == []
    assert [turn.reply for turn in assistant.turns] == ["Okay, not saved.", "Hi."]


async def test_unclear_answer_is_asked_once_more(tmp_path):
    heard = ["note", "Friday", "yes please"]
    _, texts, _, notes = await converse(tmp_path, heard, [NOTE, "Saved."])
    assert ("assistant", "Sorry, please say just yes or no.") in texts
    assert len(notes) == 1


async def test_two_unclear_answers_save_nothing(tmp_path):
    heard = ["note", "Friday", "yes but on Monday"]
    assert (await converse(tmp_path, heard, [NOTE, "Not saved."]))[3] == []


async def test_silence_saves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant_module, "CONFIRM_TIMEOUT_S", 0.2)
    _, texts, _, notes = await converse(tmp_path, ["note"], [NOTE, "Not saved."])
    assert notes == []
    assert ("you", "(no answer)") in texts


async def test_a_quiet_background_voice_cannot_approve(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant_module, "CONFIRM_TIMEOUT_S", 0.5)
    _, _, _, notes = await converse(
        tmp_path, ["note", "Yes."], [NOTE, "Not saved."], [1.0, 0.05], LoudnessGate(12.0)
    )
    assert notes == []


async def test_tts_failure_during_the_question_saves_nothing(tmp_path):
    assistant, _, _, notes = await converse(
        tmp_path, ["note"], [NOTE, "Saved."], tts=FakeTTS(fail=True)
    )
    assert assistant.turns[0].error == "tts"
    assert notes == []


async def test_stt_failure_during_the_answer_is_reported_as_stt(tmp_path):
    texts = ["note", "Yes."]
    agent = Agent(ScriptedLLM(NOTE, "Saved."), default_registry(database=tmp_path / "n.db"))
    stt = FakeSTT(texts, fail_on_call=2)
    assistant = VoiceAssistant(stt, agent, FakeTTS(), FakeSpeaker(), Conversation("s"))
    mic = AttentiveMic([speech(), speech()])
    mic.assistant = assistant
    task = asyncio.create_task(assistant.run(mic, LevelVAD(), Endpointer()))
    async with asyncio.timeout(10):
        while not assistant.turns:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert assistant.turns[0].error == "stt"
    assert NoteStore(tmp_path / "n.db").all() == []


async def test_stopping_while_waiting_for_the_answer_saves_nothing(tmp_path):
    agent = Agent(ScriptedLLM(NOTE, "Saved."), default_registry(database=tmp_path / "n.db"))
    assistant = VoiceAssistant(
        FakeSTT(["note"]), agent, FakeTTS(), FakeSpeaker(), Conversation("s")
    )
    mic = AttentiveMic([speech()])
    mic.assistant = assistant
    task = asyncio.create_task(assistant.run(mic, LevelVAD(), Endpointer()))
    async with asyncio.timeout(10):
        while assistant.state != State.CONFIRMING:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert assistant.turns[0].cancelled
    assert NoteStore(tmp_path / "n.db").all() == []


async def test_safe_tool_works_by_voice_without_a_question(tmp_path):
    agent = Agent(ScriptedLLM(SUM, "It is 17907."), default_registry(database=tmp_path / "n.db"))
    assistant = VoiceAssistant(
        FakeSTT(["381 times 47"]), agent, FakeTTS(), FakeSpeaker(), Conversation("s")
    )
    await run_loop(assistant, speech_then_pause(), turns_expected=1)
    assert assistant.turns[0].reply == "It is 17907."

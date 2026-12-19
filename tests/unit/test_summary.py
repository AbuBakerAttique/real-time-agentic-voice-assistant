import asyncio
import time

import pytest
from test_assistant import FakeMic, FakeSTT, FakeVAD, make, speech_then_pause

from voiceagent.llm.conversation import Conversation
from voiceagent.llm.summary import update_summary
from voiceagent.vad.endpointer import Endpointer


class NotesLLM:
    def __init__(self, notes="They talked about <b>cats</b>."):
        self.notes = notes
        self.calls = []
        self.adapter = []

    def stream(self, messages, tools=None, max_tokens=None, temperature=None, adapter=True):
        self.calls.append((messages, tools))
        self.adapter.append(adapter)
        yield self.notes if len(self.calls) % 2 else "x"


def full_conversation():
    conversation = Conversation("system", max_turns=3)
    for number in range(4):
        conversation.commit(f"question {number}", f"answer {number}")
    return conversation


async def test_dropped_turns_go_into_the_summary_and_the_prompt():
    conversation, llm = full_conversation(), NotesLLM()
    assert conversation.dropped == [("question 0", "answer 0")]
    assert "Notes about" not in conversation.messages_for("x")[0]["content"]
    assert await update_summary(llm, conversation, [])
    assert "User: question 0\nAssistant: answer 0" in llm.calls[0][0][1]["content"]
    system = conversation.messages_for("x")[0]["content"]
    assert system.startswith("system\n\nNotes about") and "They talked about" in system
    assert "<" not in system
    assert conversation.dropped == []
    assert llm.calls[1][0][:-1] == conversation.messages_for("x")[:-1]  # read in advance
    assert llm.adapter == [False, True]  # notes by the original weights, then the normal model


async def test_the_next_summary_builds_on_the_last_one():
    conversation, llm = full_conversation(), NotesLLM("About cats.")
    await update_summary(llm, conversation, [])
    conversation.commit("question 4", "answer 4")
    await update_summary(llm, conversation, [])
    assert "Earlier notes: About cats." in llm.calls[2][0][1]["content"]


async def test_nothing_to_summarise():
    llm = NotesLLM()
    assert not await update_summary(llm, Conversation("system"), [])
    assert llm.calls == []


async def test_a_stopped_summary_is_tried_again():
    class SlowLLM(NotesLLM):
        def stream(self, messages, **options):
            while True:
                time.sleep(0.001)
                yield "word "

    conversation = full_conversation()
    task = asyncio.create_task(update_summary(SlowLLM(), conversation, []))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert conversation.dropped and not conversation.summary
    assert await update_summary(NotesLLM(), conversation, [])


def test_dropped_turns_are_limited_and_cleared():
    conversation = Conversation("system", max_turns=3)
    for number in range(50):
        conversation.commit(str(number), "x")
    assert len(conversation.dropped) == 3
    conversation.summary = "notes"
    conversation.clear()
    assert (conversation.dropped, conversation.summary) == ([], "")


async def test_work_between_turns_stops_when_the_user_speaks():
    events = []

    async def work():
        events.append("start")
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            events.append("stopped")
            raise

    assistant, _ = make(stt=FakeSTT(["one", "two"]))
    assistant._when_idle = work
    mic = FakeMic([*speech_then_pause(), *[0.0] * 100, *speech_then_pause()])
    task = asyncio.create_task(assistant.run(mic, FakeVAD(), Endpointer()))
    async with asyncio.timeout(5):
        while len(events) < 3:  # noqa: ASYNC110
            await asyncio.sleep(0.005)
    assert events == ["start", "stopped", "start"]
    assert [turn.answered for turn in assistant.turns] == [True, True]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert events[-1] == "stopped"


async def test_failing_work_does_not_end_the_conversation(caplog):
    async def work():
        raise RuntimeError("boom")

    assistant, _ = make(stt=FakeSTT(["one", "two"]))
    assistant._when_idle = work
    mic = FakeMic([*speech_then_pause(), *[0.0] * 100, *speech_then_pause()])
    task = asyncio.create_task(assistant.run(mic, FakeVAD(), Endpointer()))
    async with asyncio.timeout(5):
        while len(assistant.turns) < 2:  # noqa: ASYNC110
            assert not task.done()
            await asyncio.sleep(0.005)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "Work between two turns failed" in caplog.text

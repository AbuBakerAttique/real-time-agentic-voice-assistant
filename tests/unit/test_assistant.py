"""The conversation loop with fake models, microphone, VAD and speaker."""

import asyncio

import numpy as np
import pytest

from voiceagent.llm.conversation import Conversation
from voiceagent.pipeline.assistant import State, VoiceAssistant
from voiceagent.stt.whisper import Transcript
from voiceagent.vad.endpointer import Endpointer, Utterance


class FakeSTT:
    def __init__(self, texts, fail_on_call=None):
        self.texts = list(texts)
        self.calls = 0
        self.fail_on_call = fail_on_call

    def transcribe_detailed(self, audio):
        self.calls += 1
        text = self.texts.pop(0)  # one text per utterance, also when failing
        if self.calls == self.fail_on_call:
            raise RuntimeError("whisper crashed")
        return Transcript(text, 0.01, -0.2, len(audio) / 16_000, 0.1)


class FakeLLM:
    def __init__(self, fail=False):
        self.fail = fail
        self.prompts = []

    def stream(self, messages):
        self.prompts.append(messages)
        if self.fail:
            raise RuntimeError("out of memory")
        yield from ["You said ", messages[-1]["content"], "."]


class FakeTTS:
    def __init__(self, fail=False):
        self.fail = fail

    def synthesize(self, text):
        if self.fail:
            raise RuntimeError("tts crashed")
        return np.ones(10, dtype=np.float32)


class FakeSpeaker:
    played_samples = 0

    def __init__(self):
        self.played = 0

    def play(self, audio):
        self.played += 1

    def stop(self):
        pass

    async def drained(self):
        await asyncio.sleep(0)


def utterance() -> Utterance:
    return Utterance(np.zeros(16_000, dtype=np.float32), 16_000)


def make(stt=None, llm=None, tts=None):
    states = []
    assistant = VoiceAssistant(
        stt or FakeSTT(["hello"]),
        llm or FakeLLM(),
        tts or FakeTTS(),
        FakeSpeaker(),
        Conversation("system"),
        on_state=states.append,
    )
    return assistant, states


async def test_turn_goes_through_thinking_and_speaking_back_to_listening():
    assistant, states = make()
    record = await assistant.handle_utterance(utterance())
    assert record.answered and record.reply == "You said hello."
    assert states == [State.THINKING, State.SPEAKING, State.LISTENING]
    assert record.first_audio_s >= record.first_token_s >= record.stt_s > 0


@pytest.mark.parametrize(
    ("stage", "kwargs"),
    [
        ("stt", {"stt": FakeSTT(["x"], fail_on_call=1)}),
        ("llm", {"llm": FakeLLM(fail=True)}),
        ("tts", {"tts": FakeTTS(fail=True)}),
    ],
)
async def test_failed_stage_is_logged_and_returns_to_listening(stage, kwargs, caplog):
    assistant, states = make(**kwargs)
    record = await assistant.handle_utterance(utterance())
    assert record.error == stage
    assert assistant.state == State.LISTENING and states[-1] == State.LISTENING
    assert assistant.conversation.turns == []
    assert f"{stage} failed" in caplog.text


async def test_hallucinated_transcript_is_ignored_without_calling_the_llm():
    llm = FakeLLM()
    assistant, _ = make(stt=FakeSTT(["Thanks for watching!"]), llm=llm)
    # make the stock phrase look unsure
    assistant.stt.transcribe_detailed = lambda audio: Transcript("Thank you.", 0.5, -0.9, 1, 0.1)
    record = await assistant.handle_utterance(utterance())
    assert record.ignored == "stock phrase"
    assert llm.prompts == []


async def test_follow_up_turn_sees_earlier_turn_in_the_prompt():
    llm = FakeLLM()
    assistant, _ = make(stt=FakeSTT(["capital of France", "how many people live there"]), llm=llm)
    await assistant.handle_utterance(utterance())
    await assistant.handle_utterance(utterance())
    contents = [m["content"] for m in llm.prompts[1]]
    assert "capital of France" in contents and "how many people live there" in contents


async def test_reply_is_recorded_on_the_turn_that_drops_old_history():
    assistant, _ = make(stt=FakeSTT(["one", "two", "three"]))
    assistant.conversation.max_turns = 2
    for _ in range(3):
        record = await assistant.handle_utterance(utterance())
    assert record.reply == "You said three."


# --- the full loop with a fake microphone and VAD ---------------------------------

SPEECH, SILENCE = 1.0, 0.0


class FakeMic:
    """Yields frames whose value says whether they are speech; then waits forever."""

    def __init__(self, pattern):
        self.frames = [np.full(512, v, dtype=np.float32) for v in pattern]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.frames:
            await asyncio.sleep(3600)
        await asyncio.sleep(0.001)  # real frames arrive every 32 ms
        return self.frames.pop(0)


class FakeVAD:
    def probability(self, frame):
        return float(frame[0])

    def reset(self):
        pass


def speech_then_pause(frames_of_speech=20, frames_of_silence=40):
    return [SPEECH] * frames_of_speech + [SILENCE] * frames_of_silence


async def run_loop(assistant, pattern, turns_expected):
    task = asyncio.create_task(assistant.run(FakeMic(pattern), FakeVAD(), Endpointer()))
    for _ in range(500):
        await asyncio.sleep(0.01)
        if len(assistant.turns) >= turns_expected and assistant.state == State.LISTENING:
            break
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_loop_answers_turns_and_survives_a_failed_stage():
    stt = FakeSTT(["first", "second", "third"], fail_on_call=1)
    assistant, _ = make(stt=stt)
    await run_loop(assistant, speech_then_pause() * 3, turns_expected=3)
    assert [t.error for t in assistant.turns] == ["stt", None, None]
    assert [t.reply for t in assistant.turns[1:]] == ["You said second.", "You said third."]
    assert len(assistant.conversation.turns) == 2


async def test_speech_while_busy_is_ignored():
    class SlowSTT(FakeSTT):
        def transcribe_detailed(self, audio):
            import time

            time.sleep(0.3)  # the next utterance ends while this one is processed
            return super().transcribe_detailed(audio)

    stt = SlowSTT(["one", "two"])
    assistant, _ = make(stt=stt)
    pattern = speech_then_pause(20, 25) + speech_then_pause(20, 25)
    await run_loop(assistant, pattern, turns_expected=1)
    await asyncio.sleep(0.5)
    assert len(assistant.turns) == 1


async def test_cancelled_turn_is_recorded_as_cancelled_not_answered():
    class HangingSTT(FakeSTT):
        def transcribe_detailed(self, audio):
            import time

            time.sleep(0.2)
            return super().transcribe_detailed(audio)

    turns_reported = []
    assistant, states = make(stt=HangingSTT(["hello"]))
    assistant._on_turn = turns_reported.append
    task = asyncio.create_task(assistant.handle_utterance(utterance()))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert assistant.turns[-1].cancelled and not assistant.turns[-1].answered
    assert turns_reported == []  # nothing printed after cancellation


async def test_stopping_the_loop_waits_for_the_turn_in_progress():
    class SlowSTT(FakeSTT):
        def transcribe_detailed(self, audio):
            import time

            time.sleep(0.2)
            return super().transcribe_detailed(audio)

    assistant, _ = make(stt=SlowSTT(["hello"]))
    task = asyncio.create_task(assistant.run(FakeMic(speech_then_pause()), FakeVAD(), Endpointer()))
    for _ in range(200):
        await asyncio.sleep(0.01)
        if assistant.state == State.THINKING:
            break
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # When run() has returned, the turn has already been wound down and recorded.
    assert len(assistant.turns) == 1 and assistant.turns[0].cancelled


def test_screen_log_has_no_traceback():
    import logging

    from voiceagent.__main__ import OneLineFormatter

    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        record = logging.LogRecord("x", logging.ERROR, "", 0, "stt failed", None, sys.exc_info())
    screen = OneLineFormatter("%(message)s").format(record)
    full = logging.Formatter("%(message)s").format(record)
    assert screen == "stt failed"
    assert "Traceback" in full and "boom" in full

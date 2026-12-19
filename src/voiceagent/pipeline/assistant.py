"""The voice conversation loop: listening -> thinking -> speaking -> listening.

    LISTENING  mic -> VAD -> endpointer, waiting for a finished utterance
    THINKING   speech to text, then the LLM until the first sentence has been synthesised
    SPEAKING   the reply plays; the LLM may still be writing later sentences
    CONFIRMING a tool needs approval: the question was spoken, waiting for yes or no

Normally half-duplex: while THINKING or SPEAKING the microphone is still read (so its
buffer never overflows), but turn events are ignored and the endpointer is reset when the
turn ends. Without this, the assistant could hear and answer its own voice.

With `barge_in_ms` the user can interrupt by speaking, which needs headphones. If an
"interruption" turns out to be the assistant's own words, it is ignored and interrupting is
switched off, because otherwise the assistant would go on answering itself. Playback stops
at once, the turn is cancelled, and what the user is saying becomes the next turn. The history
keeps only the part of the reply that was played. While a tool waits for a yes or no, and until
its result is spoken, interrupting is off: an interruption must never look like an answer, and
an approved action must not be lost from the history.

A page can also show buttons for the question and pass the click to `answer`.

Every stage can fail: the model runs out of memory, the audio device disappears, a
bug. A failure is logged with its stage name, the turn is dropped (the conversation
history is unchanged) and the assistant returns to LISTENING. It never exits because
one turn went wrong.
"""

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import StrEnum

from voiceagent.audio.speaker import Speaker
from voiceagent.core.errors import StageError
from voiceagent.core.workers import run_mlx, run_tts
from voiceagent.llm.conversation import Conversation
from voiceagent.pipeline.consent import parse_consent
from voiceagent.pipeline.listener import detect_turns
from voiceagent.pipeline.speech import SpokenReplyStats, respond_aloud
from voiceagent.stt.filters import normalise, rejection_reason
from voiceagent.vad.endpointer import Endpointer, Utterance
from voiceagent.vad.loudness import LoudnessGate, speech_level

CONFIRM_TIMEOUT_S = 10.0  # silence means no
CONTINUED_S = 15.0  # speech this soon after an unanswered turn continues it

log = logging.getLogger(__name__)


class State(StrEnum):
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    CONFIRMING = "confirming"


@dataclass
class TurnRecord:
    """What happened in one turn. Times are from the moment the endpointer decided the
    user had finished, which is `end_silence_ms` after they actually stopped talking."""

    user_text: str = ""
    reply: str = ""
    ignored: str | None = None  # why the transcript was not answered
    error: str | None = None  # the stage that failed
    cancelled: bool = False  # stopped part-way, e.g. by Ctrl+C
    interrupted: bool = False  # the user spoke; `reply` is what they had heard
    stt_s: float = 0.0
    first_token_s: float = 0.0
    first_audio_s: float = 0.0
    total_s: float = 0.0

    @property
    def answered(self) -> bool:
        stopped = self.cancelled or self.interrupted
        return not self.ignored and not self.error and not stopped


class VoiceAssistant:
    def __init__(
        self,
        stt,
        llm,
        tts,
        speaker: Speaker,
        conversation: Conversation,
        loudness: LoudnessGate | None = None,
        barge_in_ms: int | None = None,  # None: the user cannot interrupt
        when_idle: Callable[[], Awaitable] | None = None,  # after a turn; stopped when they speak
        on_state: Callable[[State], None] | None = None,
        on_text: Callable[[str, str], None] | None = None,  # (who, text)
        on_turn: Callable[[TurnRecord], None] | None = None,
        on_question_text: Callable[[str], None] | None = None,  # otherwise it goes to on_text
        # (number, text, answer), with None while the answer is open
        on_question: Callable[[int, str, bool | None], None] | None = None,
    ):
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.speaker = speaker
        self.conversation = conversation
        self.loudness = loudness
        self.barge_in_ms = barge_in_ms
        self._when_idle = when_idle
        self._idle_work: asyncio.Task | None = None
        self._on_state = on_state
        self._on_text = on_text or (lambda who, text: None)
        self._on_turn = on_turn or (lambda record: None)
        self._on_question_text = on_question_text
        self._on_question = on_question or (lambda number, text, answer: None)
        self.state = State.LISTENING
        self.turns: list[TurnRecord] = []
        self._answer_audio: asyncio.Future[Utterance] | None = None  # set while CONFIRMING
        self._clear_hearing: Callable[[], None] = lambda: None  # set by run()
        self._questions = 0
        self._click: asyncio.Future[bool] | None = None  # set while a question is open
        self._turn: asyncio.Task | None = None
        self._interrupted = False
        self._asking = False  # a question for approval is being spoken or answered
        self._protected = False  # from that question until the assistant speaks again
        self._stats = SpokenReplyStats()
        self._unanswered: tuple[str, float] | None = None  # (text, when it was interrupted)
        self._cut_off = ""  # what the assistant was saying when it was last interrupted

    def _set_state(self, state: State) -> None:
        if state != self.state:
            self.state = state
            if self._on_state is not None:
                self._on_state(state)

    async def handle_utterance(self, utterance: Utterance) -> TurnRecord:
        """Transcribe, answer and speak one utterance. Never raises a stage failure."""
        record = TurnRecord()
        self._interrupted = self._asking = self._protected = False
        self._stats = SpokenReplyStats()
        start = time.perf_counter()
        self._set_state(State.THINKING)
        try:
            await self._answer(utterance, record, start)
        except StageError as error:
            record.error = error.stage
            log.error("%s; back to listening", error, exc_info=error.__cause__)
        except Exception as error:
            record.error = "pipeline"
            log.exception("Unexpected failure (%s); back to listening", error)
        except asyncio.CancelledError:
            if not self._interrupted:
                record.cancelled = True
                raise
            record.interrupted = True
            self._keep_what_was_heard(record)
        finally:
            record.total_s = time.perf_counter() - start
            self.turns.append(record)
            if not record.cancelled:
                self._on_turn(record)
                if not record.interrupted:  # then the next turn may already have begun
                    self._set_state(State.LISTENING)
        return record

    async def _answer(self, utterance: Utterance, record: TurnRecord, start: float) -> None:
        level = speech_level(utterance.audio)
        if self.loudness is not None and self.loudness.too_quiet(level):
            record.ignored = "much quieter than you, probably a background voice"
            log.info("Ignored at %.0f dB, user at %.0f dB", level, self.loudness.reference)
            return
        try:
            transcript = await run_mlx(self.stt.transcribe_detailed, utterance.audio)
        except Exception as error:
            raise StageError("stt", error) from error
        record.stt_s = time.perf_counter() - start
        record.user_text = transcript.text
        if reason := rejection_reason(transcript):
            record.ignored = reason
            log.info("Ignored transcript (%s): %r", reason, transcript.text)
            return
        cut_off, self._cut_off = self._cut_off, ""
        if is_echo(transcript.text, cut_off):
            record.ignored = "the assistant's own voice"
            self.barge_in_ms = None
            log.warning(
                "The microphone hears the assistant, so interrupting is now off. "
                "Use headphones to interrupt."
            )
            return
        if self.loudness is not None:
            self.loudness.learn(level)
        self._on_text("you", transcript.text)

        text = transcript.text
        if self._unanswered is not None:
            # They paused, we started to think, and they went on: that is one question.
            earlier, when = self._unanswered
            self._unanswered = None
            if start - when < CONTINUED_S:
                text = record.user_text = f"{earlier} {text}"

        stats = self._stats
        await respond_aloud(
            self.llm,
            self.tts,
            self.speaker,
            self.conversation,
            text,
            stats,
            on_sentence=lambda sentence: self._on_text("assistant", sentence),
            on_audio=self._started_to_speak,
            confirm=self._confirm,
            on_question=self._protect_question,
            on_question_sentence=self._on_question_text,
        )
        record.first_token_s = record.stt_s + stats.llm.first_token_s
        record.first_audio_s = record.stt_s + stats.first_audio_s
        record.reply = stats.llm.text

    def _started_to_speak(self) -> None:
        if self._interrupted:
            return
        if not self._asking:
            self._protected = False
        self._set_state(State.SPEAKING)

    def _protect_question(self) -> None:
        self._asking = self._protected = True

    def _hear_interruption(self, endpointer: Endpointer) -> None:
        """Called for every microphone frame. Stops the turn if the user is talking."""
        if self.barge_in_ms is None or self._protected or self._interrupted:
            return
        if self._turn is None or self._turn.done() or endpointer.voiced_ms < self.barge_in_ms:
            return
        if self.loudness is not None and self.loudness.too_quiet(
            speech_level(endpointer.audio_so_far)
        ):
            return
        self._interrupted = True
        self.speaker.stop()  # first of all, so the user hears it stop
        self._turn.cancel()
        self._set_state(State.LISTENING)

    def _keep_what_was_heard(self, record: TurnRecord) -> None:
        record.reply = self._stats.heard
        self._cut_off = self._stats.spoken
        tools = list(getattr(self.llm, "tool_messages", []))
        if not record.user_text:
            return
        if record.reply or tools:
            if record.reply:
                tools.append({"role": "assistant", "content": record.reply})
            self.conversation.commit(record.user_text, record.reply, tools)
        else:
            self._unanswered = (record.user_text, time.perf_counter())

    async def _confirm(self, question: str) -> bool:
        """Wait for a spoken or clicked yes or no. The question has just been spoken."""
        self._questions += 1
        number, approved = self._questions, False
        self._click = asyncio.get_running_loop().create_future()
        voice = asyncio.create_task(self._hear_consent())
        self._on_question(number, question, None)
        try:
            done, _ = await asyncio.wait([voice, self._click], return_when=asyncio.FIRST_COMPLETED)
            # Both in the same moment: only two yeses are a yes.
            approved = all([answer.result() for answer in done])
            if voice not in done and self.speaker.busy:
                self.speaker.stop()  # it was repeating the question
            return approved
        finally:
            self._click = None
            voice.cancel()
            await asyncio.wait([voice])
            self._clear_hearing()  # a "yes" that was being said is not the next turn
            self._set_state(State.THINKING)
            self._asking = False
            self._on_question(number, question, approved)

    def answer(self, number: int, yes: bool) -> None:
        """A click. A late one must not answer the next question, so it names its question."""
        if self._click is not None and not self._click.done() and number == self._questions:
            self._click.set_result(yes is True)

    async def _hear_consent(self) -> bool:
        for last_try in (False, True):
            answer = await self._hear_answer()
            if answer is None:
                self._on_text("you", "(no answer)")
                return False
            self._on_text("you", answer)
            consent = parse_consent(answer)
            if consent is not None:
                return consent
            if not last_try:
                await self._say("Sorry, please say just yes or no.")
        return False

    async def _hear_answer(self) -> str | None:
        """The next thing the user says, or None if nothing usable comes in time."""
        try:
            async with asyncio.timeout(CONFIRM_TIMEOUT_S):
                while True:
                    self._clear_hearing()  # also drops our own question
                    self._answer_audio = asyncio.get_running_loop().create_future()
                    self._set_state(State.CONFIRMING)
                    utterance = await self._answer_audio
                    self._set_state(State.THINKING)
                    # Someone else in the room must not be able to approve.
                    if self.loudness is not None and self.loudness.too_quiet(
                        speech_level(utterance.audio)
                    ):
                        continue
                    try:
                        transcript = await run_mlx(self.stt.transcribe_detailed, utterance.audio)
                    except Exception as error:
                        raise StageError("stt", error) from error
                    if not rejection_reason(transcript):
                        return transcript.text
        except TimeoutError:
            return None
        finally:
            self._answer_audio = None
            self._set_state(State.THINKING)

    async def _say(self, text: str) -> None:
        self._on_text("assistant", text)
        try:
            audio = await run_tts(self.tts.synthesize, text)
        except Exception as error:
            raise StageError("tts", error) from error
        self._set_state(State.SPEAKING)
        self.speaker.play(audio)
        await self.speaker.drained()

    async def _work_while_idle(self) -> None:
        try:
            await self._when_idle()
        except Exception:
            log.exception("Work between two turns failed")

    async def _stop_idle_work(self) -> None:
        if self._idle_work is not None:
            self._idle_work.cancel()
            await asyncio.wait([self._idle_work])
            self._idle_work = None

    async def run(self, mic, vad, endpointer: Endpointer) -> None:
        """Listen forever (until cancelled), answering one utterance at a time."""
        pending: asyncio.Queue[Utterance] = asyncio.Queue(maxsize=1)

        def clear_hearing() -> None:
            endpointer.reset()
            vad.reset()

        self._clear_hearing = clear_hearing

        async def answer_turns() -> None:
            while True:
                utterance = await pending.get()
                await self._stop_idle_work()  # it would keep the GPU busy
                # A task of its own, so that an interruption ends the turn but not this loop.
                self._turn = asyncio.create_task(self.handle_utterance(utterance))
                await self._turn
                # Throw away what the mic picked up while we were busy, including our
                # own voice, so the next turn starts clean. If the user may interrupt, it can
                # only be the user, perhaps just starting to speak.
                if self.barge_in_ms is None:
                    clear_hearing()
                if self._when_idle is not None:
                    self._idle_work = asyncio.create_task(self._work_while_idle())

        worker = asyncio.create_task(answer_turns())
        self.state = State.LISTENING
        if self._on_state is not None:
            self._on_state(self.state)
        try:
            async for event in detect_turns(
                mic, vad, endpointer, lambda *_: self._hear_interruption(endpointer)
            ):
                if worker.done():  # only a bug can end the worker; surface it
                    worker.result()
                if self._idle_work is not None:
                    self._idle_work.cancel()  # the user speaks; be ready when they finish
                if self._answer_audio is not None:
                    if isinstance(event, Utterance) and not self._answer_audio.done():
                        self._answer_audio.set_result(event)
                    continue
                if self.state != State.LISTENING or not pending.empty():
                    continue  # half-duplex
                if isinstance(event, Utterance):
                    self._set_state(State.THINKING)
                    pending.put_nowait(event)
        finally:
            # Wait for the turn in progress to wind down (stop playback, free the GPU)
            # so nothing runs or prints after the caller has moved on.
            self._interrupted = False  # from here on, cancelling means the end
            worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker
            await self._stop_idle_work()


def is_echo(heard: str, said: str) -> bool:
    """True if most of the heard words come, in the same order, from what the assistant said."""
    words, own = normalise(heard).split(), normalise(said).split()
    blocks = SequenceMatcher(None, words, own, autojunk=False).get_matching_blocks()
    return bool(words) and sum(block.size for block in blocks) >= 0.75 * len(words)

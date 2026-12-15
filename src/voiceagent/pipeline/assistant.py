"""The voice conversation loop: listening -> thinking -> speaking -> listening.

    LISTENING  mic -> VAD -> endpointer, waiting for a finished utterance
    THINKING   speech to text, then the LLM until the first sentence has been synthesised
    SPEAKING   the reply plays; the LLM may still be writing later sentences

Half-duplex: while THINKING or SPEAKING the microphone is still read (so its buffer
never overflows), but turn events are ignored and the endpointer is reset when the
turn ends. Without this, the assistant could hear and answer its own voice.
Interrupting it while it speaks (barge-in) is Phase 13.

Every stage can fail: the model runs out of memory, the audio device disappears, a
bug. A failure is logged with its stage name, the turn is dropped (the conversation
history is unchanged) and the assistant returns to LISTENING. It never exits because
one turn went wrong.
"""

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from voiceagent.audio.speaker import Speaker
from voiceagent.core.errors import StageError
from voiceagent.core.workers import run_mlx
from voiceagent.llm.conversation import Conversation
from voiceagent.pipeline.listener import detect_turns
from voiceagent.pipeline.speech import respond_aloud
from voiceagent.stt.filters import rejection_reason
from voiceagent.vad.endpointer import Endpointer, Utterance
from voiceagent.vad.loudness import LoudnessGate, speech_level

log = logging.getLogger(__name__)


class State(StrEnum):
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


@dataclass
class TurnRecord:
    """What happened in one turn. Times are from the moment the endpointer decided the
    user had finished, which is `end_silence_ms` after they actually stopped talking."""

    user_text: str = ""
    reply: str = ""
    ignored: str | None = None  # why the transcript was not answered
    error: str | None = None  # the stage that failed
    cancelled: bool = False  # stopped part-way, e.g. by Ctrl+C
    stt_s: float = 0.0
    first_token_s: float = 0.0
    first_audio_s: float = 0.0
    total_s: float = 0.0

    @property
    def answered(self) -> bool:
        return not self.ignored and not self.error and not self.cancelled


class VoiceAssistant:
    def __init__(
        self,
        stt,
        llm,
        tts,
        speaker: Speaker,
        conversation: Conversation,
        loudness: LoudnessGate | None = None,
        on_state: Callable[[State], None] | None = None,
        on_text: Callable[[str, str], None] | None = None,  # (who, text)
        on_turn: Callable[[TurnRecord], None] | None = None,
    ):
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.speaker = speaker
        self.conversation = conversation
        self.loudness = loudness
        self._on_state = on_state
        self._on_text = on_text or (lambda who, text: None)
        self._on_turn = on_turn or (lambda record: None)
        self.state = State.LISTENING
        self.turns: list[TurnRecord] = []

    def _set_state(self, state: State) -> None:
        if state != self.state:
            self.state = state
            if self._on_state is not None:
                self._on_state(state)

    async def handle_utterance(self, utterance: Utterance) -> TurnRecord:
        """Transcribe, answer and speak one utterance. Never raises a stage failure."""
        record = TurnRecord()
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
            record.cancelled = True
            raise
        finally:
            record.total_s = time.perf_counter() - start
            self.turns.append(record)
            if not record.cancelled:
                self._on_turn(record)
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
        if self.loudness is not None:
            self.loudness.learn(level)
        self._on_text("you", transcript.text)

        turns_before = len(self.conversation.turns)
        stats = await respond_aloud(
            self.llm,
            self.tts,
            self.speaker,
            self.conversation,
            transcript.text,
            on_sentence=lambda sentence: self._on_text("assistant", sentence),
            on_first_audio=lambda: self._set_state(State.SPEAKING),
        )
        record.first_token_s = record.stt_s + stats.llm.first_token_s
        record.first_audio_s = record.stt_s + stats.first_audio_s
        if len(self.conversation.turns) > turns_before:
            record.reply = self.conversation.turns[-1][1]

    async def run(self, mic, vad, endpointer: Endpointer) -> None:
        """Listen forever (until cancelled), answering one utterance at a time."""
        pending: asyncio.Queue[Utterance] = asyncio.Queue(maxsize=1)

        async def answer_turns() -> None:
            while True:
                utterance = await pending.get()
                await self.handle_utterance(utterance)
                # Throw away what the mic picked up while we were busy, including our
                # own voice, so the next turn starts clean.
                endpointer.reset()
                vad.reset()

        worker = asyncio.create_task(answer_turns())
        self.state = State.LISTENING
        if self._on_state is not None:
            self._on_state(self.state)
        try:
            async for event in detect_turns(mic, vad, endpointer):
                if worker.done():  # only a bug can end the worker; surface it
                    worker.result()
                if self.state != State.LISTENING or not pending.empty():
                    continue  # half-duplex
                if isinstance(event, Utterance):
                    self._set_state(State.THINKING)
                    pending.put_nowait(event)
        finally:
            # Wait for the turn in progress to wind down (stop playback, free the GPU)
            # so nothing runs or prints after the caller has moved on.
            worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker

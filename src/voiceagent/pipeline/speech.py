"""Speak the LLM's reply: tokens -> sentences -> Kokoro -> speaker, overlapping.

Two tasks run side by side, joined by a queue of sentences:

  write:  LLM tokens -> SentenceChunker -> queue
  speak:  queue -> Kokoro (TTS thread) -> Speaker

So while Kokoro turns sentence 1 into audio and the speaker plays it, the LLM is
already writing sentence 2. The user hears the start of the reply after roughly
"time to first sentence + time to synthesise it", not after the whole reply.

A TaskGroup runs the two tasks: if either fails, the other is cancelled, playback
stops, and a StageError ("llm" or "tts") reaches the caller, which logs it and goes
back to listening.

If a tool needs approval, `write` speaks the question through the same queue, waits until it
has been played, and only then lets `confirm` collect the answer.

If the turn is cancelled because the user interrupts, `stats.heard` tells how much of the reply
really came out of the speaker.
"""

import asyncio
import time
from collections.abc import Callable
from contextlib import aclosing
from dataclasses import dataclass, field

from voiceagent.agent.graph import Agent, Ask
from voiceagent.audio.speaker import Speaker
from voiceagent.core.errors import StageError
from voiceagent.core.workers import run_tts
from voiceagent.llm.conversation import Conversation
from voiceagent.llm.engine import LLMEngine
from voiceagent.pipeline.responder import ReplyStats, stream_reply
from voiceagent.tts.chunker import SentenceChunker
from voiceagent.tts.kokoro import KokoroTTS


@dataclass
class SpokenReplyStats:
    llm: ReplyStats = field(default_factory=ReplyStats)
    first_sentence_s: float = 0.0  # from the start of the turn
    first_audio_s: float = 0.0  # first sentence synthesised and queued for playback
    tts_s: list[float] = field(default_factory=list)  # synthesis time per sentence
    sentences: int = 0
    heard: str = ""  # set when the reply was cut off
    spoken: str = ""  # all text sent to the speaker, heard or not


async def respond_aloud(
    llm: LLMEngine | Agent,
    tts: KokoroTTS,
    speaker: Speaker,
    conversation: Conversation,
    user_text: str,
    stats: SpokenReplyStats | None = None,
    on_sentence: Callable[[str], None] | None = None,
    on_audio: Callable[[], None] | None = None,  # called for every sentence that is played
    confirm: Ask | None = None,
    on_question: Callable[[], None] | None = None,  # before a question for `confirm` is spoken
    on_question_sentence: Callable[[str], None] | None = None,  # instead of `on_sentence`
) -> SpokenReplyStats:
    stats = stats if stats is not None else SpokenReplyStats()
    # (sentence, is it part of the reply?) Questions for approval are not.
    sentences: asyncio.Queue[tuple[str, bool] | None] = asyncio.Queue()
    start = time.perf_counter()
    played_before = speaker.played_samples
    queued: list[tuple[str, int]] = []  # text of the reply (or "") and its length in samples

    def emit(sentence: str, part_of_reply: bool = True) -> None:
        if not stats.first_sentence_s:
            stats.first_sentence_s = time.perf_counter() - start
        sentences.put_nowait((sentence, part_of_reply))

    async def write() -> None:
        chunker = SentenceChunker()

        async def ask(question: str) -> bool:
            # Say what the LLM wrote before the tool call, then the question.
            for sentence in chunker.flush():
                emit(sentence)
            if on_question is not None:
                on_question()
            spoken = SentenceChunker()  # a long note is spoken in parts, like a reply
            for sentence in [*spoken.push(question), *spoken.flush()]:
                emit(sentence, part_of_reply=False)
            await sentences.join()
            await speaker.drained()
            return await confirm(question)

        try:
            reply = stream_reply(
                llm,
                conversation,
                user_text,
                stats.llm,
                commit=False,
                ask=ask if confirm is not None else None,
            )
            async with aclosing(reply) as pieces:
                async for piece in pieces:
                    for sentence in chunker.push(piece):
                        emit(sentence)
            # A one-sentence reply has no space after its final dot, so it only
            # comes out here, when the reply ends.
            for sentence in chunker.flush():
                emit(sentence)
        except StageError:  # from confirm, which names its own stage
            raise
        except Exception as error:
            raise StageError("llm", error) from error
        finally:
            sentences.put_nowait(None)

    async def speak() -> None:
        while (item := await sentences.get()) is not None:
            sentence, part_of_reply = item
            show = on_sentence if part_of_reply else on_question_sentence or on_sentence
            if show is not None:
                show(sentence)
            t = time.perf_counter()
            try:
                audio = await run_tts(tts.synthesize, sentence)
            except Exception as error:
                raise StageError("tts", error) from error
            stats.tts_s.append(time.perf_counter() - t)
            stats.sentences += 1
            speaker.play(audio)
            stats.spoken += sentence + " "
            queued.append((sentence if part_of_reply else "", len(audio)))
            if not stats.first_audio_s:
                stats.first_audio_s = time.perf_counter() - start
            if on_audio is not None:
                on_audio()
            sentences.task_done()

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(write())
            group.create_task(speak())
        await speaker.drained()
    except BaseExceptionGroup as group:
        speaker.stop()  # do not keep talking after a failure
        # Re-raise the stage error itself, so callers can simply `except StageError`.
        stage_errors = [e for e in group.exceptions if isinstance(e, StageError)]
        if stage_errors:
            raise stage_errors[0] from stage_errors[0].__cause__
        raise
    except BaseException:
        speaker.stop()  # cancelled: the user interrupted, or Ctrl+C
        stats.heard = heard_text(queued, speaker.played_samples - played_before)
        raise
    # Only now, with the whole reply written and played, does the turn enter the
    # history: the model must not believe the user heard something they did not.
    conversation.commit(user_text, stats.llm.text, stats.llm.messages)
    return stats


def heard_text(queued: list[tuple[str, int]], played: int) -> str:
    """The text that was played. A sentence that was cut off is cut at about the right word,
    assuming that all its words take the same time. There is no mark for the cut, because the
    model would see it in the history and copy it."""
    heard = []
    for text, samples in queued:
        if played < samples:
            words = text.split()
            if part := words[: int(len(words) * played / samples)]:
                heard.append(" ".join(part))
            break
        if text:
            heard.append(text)
        played -= samples
    return " ".join(heard)

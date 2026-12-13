"""Speak the LLM's reply: tokens -> sentences -> Kokoro -> speaker, overlapping.

Two tasks run side by side, joined by a queue of sentences:

  write:  LLM tokens -> SentenceChunker -> queue
  speak:  queue -> Kokoro (TTS thread) -> Speaker

So while Kokoro turns sentence 1 into audio and the speaker plays it, the LLM is
already writing sentence 2. The user hears the start of the reply after roughly
"time to first sentence + time to synthesise it", not after the whole reply.

A TaskGroup runs the two tasks: if either fails, the other is cancelled and the error
reaches the caller, which logs it and goes back to listening.
"""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from voiceagent.audio.speaker import Speaker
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


async def respond_aloud(
    llm: LLMEngine,
    tts: KokoroTTS,
    speaker: Speaker,
    conversation: Conversation,
    user_text: str,
    stats: SpokenReplyStats | None = None,
    on_sentence: Callable[[str], None] | None = None,
) -> SpokenReplyStats:
    stats = stats if stats is not None else SpokenReplyStats()
    sentences: asyncio.Queue[str | None] = asyncio.Queue()
    start = time.perf_counter()

    def emit(sentence: str) -> None:
        if not stats.first_sentence_s:
            stats.first_sentence_s = time.perf_counter() - start
        sentences.put_nowait(sentence)

    async def write() -> None:
        chunker = SentenceChunker()
        try:
            async for piece in stream_reply(llm, conversation, user_text, stats.llm):
                for sentence in chunker.push(piece):
                    emit(sentence)
            # A one-sentence reply has no space after its final dot, so it only
            # comes out here, when the reply ends.
            for sentence in chunker.flush():
                emit(sentence)
        finally:
            sentences.put_nowait(None)

    async def speak() -> None:
        while (sentence := await sentences.get()) is not None:
            if on_sentence is not None:
                on_sentence(sentence)
            t = time.perf_counter()
            audio = await run_tts(tts.synthesize, sentence)
            stats.tts_s.append(time.perf_counter() - t)
            stats.sentences += 1
            if not stats.first_audio_s:
                stats.first_audio_s = time.perf_counter() - start
            speaker.play(audio)

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(write())
            group.create_task(speak())
        await speaker.drained()
    except BaseException:
        speaker.stop()  # do not keep talking after a failure or cancellation
        raise
    return stats

"""Talk to the local assistant, by keyboard or by voice, and hear the replies.

uv run python scripts/chat.py                  # type; /reset clears history, /quit ends
uv run python scripts/chat.py --voice          # speak: mic -> VAD -> Whisper -> LLM -> Kokoro
uv run python scripts/chat.py --mute           # print replies only, no speech

Use headphones with --voice. The microphone is ignored while the assistant thinks and
speaks (half-duplex), so it does not answer itself; interrupting it comes in Phase 13.

After each reply: time to first token, to first sentence and to first audio (all from
the end of your message), and how many turns are remembered.
"""

import argparse
import asyncio
import contextlib
import logging

from voiceagent.core.settings import Settings, enforce_offline

enforce_offline()

from voiceagent.core.workers import run_mlx, run_tts  # noqa: E402
from voiceagent.llm.conversation import Conversation  # noqa: E402
from voiceagent.llm.prompts import VOICE_SYSTEM_PROMPT  # noqa: E402
from voiceagent.pipeline.responder import ReplyStats, stream_reply  # noqa: E402

log = logging.getLogger("chat")


class Assistant:
    def __init__(self, llm, conversation: Conversation, tts=None, speaker=None):
        self.llm = llm
        self.conversation = conversation
        self.tts = tts
        self.speaker = speaker

    async def answer(self, text: str) -> None:
        try:
            if self.tts is None:
                await self._answer_in_text(text)
            else:
                await self._answer_aloud(text)
        except Exception:
            log.exception("Answering failed; the turn was not saved")

    async def _answer_in_text(self, text: str) -> None:
        stats = ReplyStats()
        print("assistant> ", end="", flush=True)
        async for piece in stream_reply(self.llm, self.conversation, text, stats):
            print(piece, end="", flush=True)
        print(
            f"\n  [first token {stats.first_token_s * 1000:.0f} ms, "
            f"{stats.tokens_per_s:.0f} tokens/s, "
            f"remembering {len(self.conversation.turns)} turns]\n"
        )

    async def _answer_aloud(self, text: str) -> None:
        from voiceagent.pipeline.speech import respond_aloud

        stats = await respond_aloud(
            self.llm,
            self.tts,
            self.speaker,
            self.conversation,
            text,
            on_sentence=lambda s: print(f"assistant> {s}", flush=True),
        )
        tts_ms = sum(stats.tts_s) / max(len(stats.tts_s), 1) * 1000
        print(
            f"  [first token {stats.llm.first_token_s * 1000:.0f} ms, "
            f"first sentence {stats.first_sentence_s * 1000:.0f} ms, "
            f"first audio {stats.first_audio_s * 1000:.0f} ms, "
            f"Kokoro {tts_ms:.0f} ms per sentence, "
            f"remembering {len(self.conversation.turns)} turns]\n"
        )


async def keyboard_chat(assistant: Assistant) -> None:
    while True:
        text = (await asyncio.to_thread(input, "you> ")).strip()
        if text == "/quit":
            return
        if text == "/reset":
            assistant.conversation.clear()
            print("  [history cleared]\n")
        elif text:
            await assistant.answer(text)


async def voice_chat(assistant: Assistant, settings: Settings) -> None:
    from voiceagent.audio.microphone import Microphone
    from voiceagent.pipeline.listener import detect_turns
    from voiceagent.stt.filters import rejection_reason
    from voiceagent.stt.whisper import WhisperSTT
    from voiceagent.vad.endpointer import Endpointer, Utterance
    from voiceagent.vad.silero import SileroVAD

    stt = WhisperSTT(settings)
    await run_mlx(stt.warm_up)
    vad = SileroVAD(settings)
    endpointer = Endpointer.from_settings(settings, frame_size=vad.frame_size)
    utterances: asyncio.Queue[Utterance] = asyncio.Queue(maxsize=1)
    busy = asyncio.Event()  # set while transcribing, thinking or speaking

    async def handle_turns() -> None:
        while True:
            utterance = await utterances.get()
            try:
                t = await run_mlx(stt.transcribe_detailed, utterance.audio)
                if reason := rejection_reason(t):
                    print(f"  [ignored ({reason}): {t.text!r}]")
                    continue
                print(f"you> {t.text}  [Whisper {t.processing_s * 1000:.0f} ms]")
                await assistant.answer(t.text)
            except Exception:
                log.exception("Whisper failed; listening again")
            finally:
                # Whatever the mic picked up meanwhile is thrown away.
                endpointer.reset()
                vad.reset()
                busy.clear()
                print("listening...")

    print("Listening. Speak, then pause. Ctrl+C to stop.\n")
    worker = asyncio.create_task(handle_turns())
    try:
        async with Microphone(vad.sample_rate, vad.frame_size, settings.input_device) as mic:
            async for event in detect_turns(mic, vad, endpointer):
                if busy.is_set():
                    continue  # half-duplex: not listening while busy
                if isinstance(event, Utterance):
                    busy.set()
                    utterances.put_nowait(event)
    finally:
        worker.cancel()


async def main_async(voice: bool, mute: bool) -> None:
    from voiceagent.llm.engine import LLMEngine

    settings = Settings()
    print("Loading models...")
    llm = await run_mlx(LLMEngine, settings)
    await run_mlx(llm.warm_up)
    conversation = Conversation(VOICE_SYSTEM_PROMPT, max_turns=settings.history_turns)

    async with contextlib.AsyncExitStack() as stack:
        tts = speaker = None
        if not mute:
            from voiceagent.audio.speaker import Speaker
            from voiceagent.tts.kokoro import KokoroTTS

            tts = await run_tts(KokoroTTS, settings)
            await run_tts(tts.synthesize, "Warm up.")
            speaker = await stack.enter_async_context(Speaker(tts.sample_rate))
        assistant = Assistant(llm, conversation, tts, speaker)
        if voice:
            await voice_chat(assistant, settings)
        else:
            await keyboard_chat(assistant)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--voice", action="store_true", help="speak instead of typing")
    parser.add_argument("--mute", action="store_true", help="print replies without speaking")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="\n%(levelname)s %(name)s: %(message)s")
    with contextlib.suppress(KeyboardInterrupt, EOFError):
        asyncio.run(main_async(args.voice, args.mute))


if __name__ == "__main__":
    main()

"""Talk to the local LLM with conversation history, by keyboard or by voice.

uv run python scripts/chat.py            # type messages; /reset clears history, /quit ends
uv run python scripts/chat.py --voice    # speak: microphone -> VAD -> Whisper -> LLM

Replies are printed as they are generated (not spoken yet; Kokoro comes next). After
each reply: time to first token, generation speed and how many turns are remembered.
"""

import argparse
import asyncio
import contextlib
import logging

from voiceagent.core.settings import Settings, enforce_offline

enforce_offline()

from voiceagent.core.workers import run_mlx  # noqa: E402
from voiceagent.llm.conversation import Conversation  # noqa: E402
from voiceagent.llm.prompts import VOICE_SYSTEM_PROMPT  # noqa: E402
from voiceagent.pipeline.responder import ReplyStats, stream_reply  # noqa: E402

log = logging.getLogger("chat")


async def answer(llm, conversation: Conversation, text: str) -> None:
    stats = ReplyStats()
    print("assistant> ", end="", flush=True)
    try:
        async for piece in stream_reply(llm, conversation, text, stats):
            print(piece, end="", flush=True)
    except Exception:
        log.exception("The LLM failed; the turn was not saved")
        return
    print(
        f"\n  [first token {stats.first_token_s * 1000:.0f} ms, "
        f"{stats.tokens_per_s:.0f} tokens/s, {stats.tokens} tokens, "
        f"remembering {len(conversation.turns)} turns]\n"
    )


async def keyboard_chat(llm, conversation: Conversation) -> None:
    while True:
        text = (await asyncio.to_thread(input, "you> ")).strip()
        if text == "/quit":
            return
        if text == "/reset":
            conversation.clear()
            print("  [history cleared]\n")
        elif text:
            await answer(llm, conversation, text)


async def voice_chat(llm, conversation: Conversation, settings: Settings) -> None:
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
    utterances: asyncio.Queue[Utterance] = asyncio.Queue()

    async def handle_turns() -> None:
        # One turn at a time: speech that arrives while the LLM is answering waits here.
        while True:
            utterance = await utterances.get()
            try:
                t = await run_mlx(stt.transcribe_detailed, utterance.audio)
            except Exception:
                log.exception("Whisper failed; listening again")
                continue
            if reason := rejection_reason(t):
                print(f"  [ignored ({reason}): {t.text!r}]")
                continue
            print(f"you> {t.text}  [Whisper {t.processing_s * 1000:.0f} ms]")
            await answer(llm, conversation, t.text)

    print("Listening. Speak, then pause. Ctrl+C to stop.\n")
    worker = asyncio.create_task(handle_turns())
    try:
        async with Microphone(vad.sample_rate, vad.frame_size, settings.input_device) as mic:
            async for event in detect_turns(mic, vad, endpointer):
                if isinstance(event, Utterance):
                    utterances.put_nowait(event)
    finally:
        worker.cancel()


async def main_async(voice: bool) -> None:
    from voiceagent.llm.engine import LLMEngine

    settings = Settings()
    print("Loading the LLM...")
    llm = await run_mlx(LLMEngine, settings)
    await run_mlx(llm.warm_up)
    conversation = Conversation(VOICE_SYSTEM_PROMPT, max_turns=settings.history_turns)
    if voice:
        await voice_chat(llm, conversation, settings)
    else:
        await keyboard_chat(llm, conversation)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--voice", action="store_true", help="speak instead of typing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="\n%(levelname)s %(name)s: %(message)s")
    with contextlib.suppress(KeyboardInterrupt, EOFError):
        asyncio.run(main_async(args.voice))


if __name__ == "__main__":
    main()

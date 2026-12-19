"""Type to the local assistant and hear (or only read) the replies.

uv run python scripts/chat.py           # type; /reset clears history, /quit ends
uv run python scripts/chat.py --mute    # print replies only, no speech

The assistant can use its tools here. It asks before it saves a note or changes a file.
VOICEAGENT_ALL_TOOLS=true adds the newer tools for reading and changing project files.

Useful to test the LLM and TTS without the microphone. To talk by voice: uv run voiceagent

After each reply: time to first token, to first sentence and to first audio (all from
the end of your message), and how many turns are remembered.
"""

import argparse
import asyncio
import contextlib
import logging

from voiceagent.core.settings import Settings, enforce_offline

enforce_offline()

from voiceagent.agent.graph import Agent  # noqa: E402
from voiceagent.app import Toolbox  # noqa: E402
from voiceagent.core.workers import run_mlx, run_tts  # noqa: E402
from voiceagent.llm.conversation import Conversation  # noqa: E402
from voiceagent.llm.summary import update_summary  # noqa: E402
from voiceagent.mcp.client import external_tools  # noqa: E402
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
        async for piece in stream_reply(self.llm, self.conversation, text, stats, ask=ask):
            print(piece, end="", flush=True)
        print(
            f"\n  [first token {stats.first_token_s * 1000:.0f} ms, "
            f"total {stats.total_s * 1000:.0f} ms, "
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
            confirm=ask,
        )
        tts_ms = sum(stats.tts_s) / max(len(stats.tts_s), 1) * 1000
        print(
            f"  [first token {stats.llm.first_token_s * 1000:.0f} ms, "
            f"first sentence {stats.first_sentence_s * 1000:.0f} ms, "
            f"first audio {stats.first_audio_s * 1000:.0f} ms, "
            f"Kokoro {tts_ms:.0f} ms per sentence, "
            f"remembering {len(self.conversation.turns)} turns]\n"
        )


async def ask(question: str) -> bool:
    answer = await asyncio.to_thread(input, f"\n{question} [y/n] ")
    return answer.strip().lower() in ("y", "yes")


def show_tool(call, result) -> None:
    print(f"\n  [{call.name} {call.arguments}: {result.status}]", flush=True)


async def keyboard_chat(assistant: Assistant, toolbox: Toolbox) -> None:
    while True:
        text = (await asyncio.to_thread(input, "you> ")).strip()
        if text == "/quit":
            return
        if text == "/reset":
            assistant.conversation.clear()
            print("  [history cleared]\n")
        elif text:
            before = list(assistant.conversation.turns)
            await assistant.answer(text)
            if assistant.conversation.turns != before:
                toolbox.save_turn(*assistant.conversation.turns[-1])
            if toolbox.keeps_history:
                await update_summary(assistant.llm.llm, assistant.conversation, assistant.llm.tools)


async def main_async(mute: bool) -> None:
    from voiceagent.llm.engine import LLMEngine

    settings = Settings()
    toolbox = Toolbox(settings)
    registry = toolbox.registry
    print("Loading models...")
    llm = await run_mlx(LLMEngine, settings)
    async with contextlib.AsyncExitStack() as stack:
        stack.callback(toolbox.close)
        for tool in await stack.enter_async_context(external_tools(settings.mcp_servers)):
            registry.register(tool)
        agent = Agent(
            llm,
            registry,
            on_tool=show_tool,
            on_details=lambda text: print(f"\n{text}"),
            fallback_call=toolbox.fallback_call,
        )
        await run_mlx(llm.warm_up, toolbox.system_prompt(), agent.tools)
        conversation = Conversation(toolbox.system_prompt(), max_turns=settings.history_turns)

        def update_prompt() -> None:
            conversation.system_prompt = toolbox.system_prompt()

        toolbox.on_memory_change(update_prompt)

        tts = speaker = None
        if not mute:
            from voiceagent.audio.speaker import Speaker
            from voiceagent.tts.kokoro import KokoroTTS

            tts = await run_tts(KokoroTTS, settings)
            await run_tts(tts.synthesize, "Warm up.")
            speaker = await stack.enter_async_context(Speaker(tts.sample_rate))
        await keyboard_chat(Assistant(agent, conversation, tts, speaker), toolbox)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mute", action="store_true", help="print replies without speaking")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="\n%(levelname)s %(name)s: %(message)s")
    with contextlib.suppress(KeyboardInterrupt, EOFError):
        asyncio.run(main_async(args.mute))


if __name__ == "__main__":
    main()

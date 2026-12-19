"""Run the voice assistant in the terminal.

uv run voiceagent                    # talk; Ctrl+C to stop (use headphones)
VOICEAGENT_BARGE_IN=true uv run voiceagent    # interrupt it by speaking; headphones only
uv run voiceagent --web              # talk in the browser; interrupting also works with speakers
uv run voiceagent --fail-once llm    # make one stage fail on the first turn, to check
                                     # that the assistant logs it and keeps listening
"""

import argparse
import asyncio
import contextlib
import io
import logging
import statistics
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from voiceagent.core.settings import PROJECT_ROOT, Settings, enforce_offline

STAGES = ("stt", "llm", "tts")
STATE_LABELS = {
    "listening": "listening...",
    "thinking": "thinking...",
    "speaking": "speaking...",
    "confirming": "say yes or no...",
}


LOG_FILE = PROJECT_ROOT / "logs" / "voiceagent.log"


class OneLineFormatter(logging.Formatter):
    """Leaves out tracebacks; they go to the log file only."""

    def format(self, record: logging.LogRecord) -> str:
        record = logging.makeLogRecord(record.__dict__)
        record.exc_info = record.exc_text = record.stack_info = None
        return super().format(record)


def setup_logging(verbose: bool) -> None:
    """One line per problem on screen; full details, with tracebacks, in the log file.

    The log file stays on this machine (logs/ is git-ignored). It holds no audio, but
    with -v it holds transcripts of ignored speech, so it counts as personal data.
    """
    LOG_FILE.parent.mkdir(exist_ok=True)
    level = logging.INFO if verbose else logging.WARNING
    screen = logging.StreamHandler()
    screen.setFormatter(OneLineFormatter("  %(levelname)s %(name)s: %(message)s"))
    file = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(screen)
    root.addHandler(file)
    # Third-party libraries stay quiet unless something is wrong.
    for name in ("httpx", "urllib3", "huggingface_hub", "phonemizer", "numba"):
        logging.getLogger(name).setLevel(logging.WARNING)
    # Printed by Kokoro's dependencies on load; it is about their code, not ours.
    warnings.filterwarnings(
        "ignore", message=".*torch.jit.script.*is deprecated", category=FutureWarning
    )


def fail_once(obj, method: str, stage: str) -> None:
    """Replace obj.method so that its first call raises. For the forced-error test."""
    original = getattr(obj, method)
    fired = False

    def wrapper(*args, **kwargs):
        nonlocal fired
        if not fired:
            fired = True
            raise RuntimeError(f"injected {stage} failure (--fail-once {stage})")
        return original(*args, **kwargs)

    setattr(obj, method, wrapper)


def print_summary(turns) -> None:
    answered = [t for t in turns if t.answered]
    errors = [t.error for t in turns if t.error]
    ignored = [t for t in turns if t.ignored]
    cancelled = [t for t in turns if t.cancelled]
    print(
        f"\nSession: {len(turns)} turns, {len(answered)} answered, "
        f"{len(ignored)} ignored, {len(errors)} failed"
        + (f" {errors}" if errors else "")
        + (f", {len(cancelled)} cut off by Ctrl+C" if cancelled else "")
    )
    print(f"Error details: {LOG_FILE.relative_to(PROJECT_ROOT)}")
    if answered:

        def ms(values):
            return (
                f"median {statistics.median(values) * 1000:.0f} ms, max {max(values) * 1000:.0f} ms"
            )

        print(f"  transcript:   {ms([t.stt_s for t in answered])}")
        print(f"  first token:  {ms([t.first_token_s for t in answered])}")
        print(f"  first audio:  {ms([t.first_audio_s for t in answered])}")
        print("  (measured from end-of-turn detection; the user stopped talking")
        print("   end_silence_ms earlier. Too few turns for percentiles: see Phase 5.)")


async def run(args) -> None:
    from voiceagent.app import Toolbox
    from voiceagent.mcp.client import external_tools

    settings = Settings()
    async with external_tools(settings.mcp_servers) as external:
        toolbox = Toolbox(settings)
        try:
            for tool in external:
                toolbox.registry.register(tool)
            parts = await load_parts(args, settings, toolbox)
            await (talk_in_browser(parts) if args.web else talk_in_terminal(parts))
        finally:
            toolbox.close()


@dataclass
class Parts:
    """The loaded models and everything that stays the same for all conversations."""

    settings: Settings
    toolbox: Any
    stt: Any
    llm: Any
    tts: Any
    vad: Any

    def assistant(
        self,
        speaker,
        barge_in: bool,
        on_tool: Callable,  # gets the call and its result
        on_details: Callable[[str], None],  # gets what must be seen before saying yes
        on_finished: Callable,  # gets the TurnRecord and the number of remembered turns
        **callbacks,
    ):
        """A new conversation."""
        from voiceagent.llm.conversation import Conversation
        from voiceagent.llm.summary import update_summary
        from voiceagent.pipeline.assistant import VoiceAssistant
        from voiceagent.vad.loudness import LoudnessGate

        settings, toolbox = self.settings, self.toolbox
        agent = self.agent(on_tool, on_details)
        conversation = Conversation(toolbox.system_prompt(), max_turns=settings.history_turns)

        def update_prompt() -> None:
            conversation.system_prompt = toolbox.system_prompt()

        toolbox.on_memory_change(update_prompt)
        toolbox.new_conversation()

        async def summarise() -> None:
            await update_summary(self.llm, conversation, agent.tools)

        def finished(turn) -> None:
            if turn.answered or (turn.interrupted and turn.reply):
                toolbox.save_turn(turn.user_text, turn.reply)
            on_finished(turn, len(conversation.turns))

        return VoiceAssistant(
            self.stt,
            agent,
            self.tts,
            speaker,
            conversation,
            loudness=LoudnessGate(settings.background_margin_db),
            barge_in_ms=settings.barge_in_ms if barge_in else None,
            when_idle=summarise if settings.all_tools else None,
            on_turn=finished,
            **callbacks,
        )

    def agent(self, on_tool: Callable, on_details: Callable[[str], None]):
        from voiceagent.agent.graph import Agent

        return Agent(
            self.llm,
            self.toolbox.registry,
            on_tool=on_tool,
            on_details=on_details,
            fallback_call=self.toolbox.fallback_call,
        )

    def setup(self) -> dict:
        """What is running, for the web page."""
        settings = self.settings
        adapter = settings.llm_adapter
        return {
            "models": {
                "Language model": settings.llm_model,
                "Fine-tuning": "/".join(adapter.parts[-2:]) if adapter else "off (original model)",
                "Speech recognition": settings.stt_model,
                "Voice": f"{settings.tts_model}, {settings.tts_voice}",
            },
            "tools": self.toolbox.registry.permissions(),
        }

    def endpointer(self):
        from voiceagent.vad.endpointer import Endpointer

        return Endpointer.from_settings(self.settings, frame_size=self.vad.frame_size)


def describe(turn, remembering: int) -> str:
    if turn.ignored:
        heard = f", heard {turn.user_text!r}" if turn.user_text else ""
        return f"  (ignored: {turn.ignored}{heard})"
    if turn.interrupted:
        return f"  (interrupted; you had heard: {turn.reply!r})"
    if turn.error:
        return f"  ({turn.error} failed, turn dropped)"
    return (
        f"  [transcript {turn.stt_s * 1000:.0f} ms,"
        f" first token {turn.first_token_s * 1000:.0f} ms,"
        f" first audio {turn.first_audio_s * 1000:.0f} ms,"
        f" remembering {remembering} turns]"
    )


def summarise(turn, end_silence_ms: int) -> str:
    """One short line for the page."""
    if turn.ignored:
        return "Heard something, but did not answer"
    if turn.interrupted:
        return "You interrupted it"
    if turn.error:
        return "Something went wrong. Please ask again."
    # The clock of a turn starts after the silence that ends it. The user waits for that too.
    seconds = turn.first_audio_s + end_silence_ms / 1000
    return f"Started to answer about {seconds:.1f} s after you stopped speaking"


async def load_parts(args, settings: Settings, toolbox) -> Parts:
    from voiceagent.core.workers import run_mlx, run_tts
    from voiceagent.llm.engine import LLMEngine
    from voiceagent.stt import load_stt
    from voiceagent.tts.kokoro import KokoroTTS
    from voiceagent.vad.silero import SileroVAD

    print("Loading models...")
    stt = await run_mlx(load_stt, settings)
    await run_mlx(stt.warm_up)
    llm = await run_mlx(LLMEngine, settings)
    await run_mlx(llm.warm_up, toolbox.system_prompt(), toolbox.registry.schemas())
    # mlx-audio prints "Creating new KokoroPipeline..." on first use. Nothing else
    # prints during start-up, so hiding stdout for these two calls hides only that.
    with contextlib.redirect_stdout(io.StringIO()):
        tts = await run_tts(KokoroTTS, settings)
        await run_tts(tts.synthesize, "Warm up.")

    if args.fail_once:
        target = {
            "stt": (stt, "transcribe_detailed"),
            "llm": (llm, "stream"),
            "tts": (tts, "synthesize"),
        }
        fail_once(*target[args.fail_once], args.fail_once)
        print(f"The {args.fail_once} stage will fail on the first turn.")
    return Parts(settings, toolbox, stt, llm, tts, SileroVAD(settings))


async def talk_in_terminal(parts: Parts) -> None:
    from voiceagent.audio.microphone import Microphone
    from voiceagent.audio.speaker import Speaker

    settings, vad = parts.settings, parts.vad
    async with (
        Speaker(parts.tts.sample_rate) as speaker,
        Microphone(vad.sample_rate, vad.frame_size, settings.input_device) as mic,
    ):
        barge_in = settings.barge_in
        if barge_in and speaker.is_loudspeaker:
            barge_in = False
            print("Interrupting is off: the sound comes from the loudspeakers, so the assistant")
            print("would hear itself. Connect headphones and start again to use it, or use --web.")
        assistant = parts.assistant(
            speaker,
            barge_in,
            on_tool=lambda call, result: print(
                f"  [{call.name} {call.arguments}: {result.status}]"
            ),
            on_details=print,
            on_finished=lambda turn, remembering: print(describe(turn, remembering)),
            on_state=lambda state: print(STATE_LABELS[state]),
            on_text=lambda who, text: print(f"  {who:>9}: {text}"),
        )
        print("Ready. Speak, then pause. Ctrl+C to stop.\n")
        try:
            await assistant.run(mic, vad, parts.endpointer())
        finally:
            print_summary(assistant.turns)


def browser_assistant(parts: Parts, speaker, send: Callable[[dict], None]):
    """A conversation that is shown on the page. `static/app.js` handles these messages."""
    send({"type": "hello", "rate": parts.tts.sample_rate})

    def show_tool(call, result) -> None:
        send(
            {
                "type": "tool",
                "name": call.name,
                "arguments": call.arguments,
                "status": str(result.status),
                "result": result.output if result.ok else result.error,
            }
        )

    return parts.assistant(
        speaker,
        True,  # the browser removes the assistant's own voice from the microphone
        on_tool=show_tool,
        on_details=lambda text: send({"type": "details", "text": text.strip()}),
        on_finished=lambda turn, remembering: send(
            {
                "type": "turn",
                "summary": summarise(turn, parts.settings.end_silence_ms),
                "details": describe(turn, remembering).strip(" ()[]"),
            }
        ),
        on_state=lambda state: send({"type": "state", "state": str(state)}),
        on_text=lambda who, text: send({"type": "text", "who": who, "text": text}),
        on_question_text=lambda text: send({"type": "text", "who": "question", "text": text}),
        on_question=lambda number, text, answer: send(
            {"type": "question", "number": number, "text": text, "answer": answer}
        ),
    )


async def talk_in_browser(parts: Parts) -> None:
    from voiceagent.api.pages import pages
    from voiceagent.api.server import create_app, serve

    port = parts.settings.web_port
    app = create_app(
        port,
        partial(browser_assistant, parts),
        parts.vad,
        parts.endpointer,
        pages(parts.toolbox, parts.setup()),
    )
    print(f"Ready. Open http://127.0.0.1:{port} in Chrome. Ctrl+C to stop.")
    await serve(app, port)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="voiceagent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--web", action="store_true", help="talk in the browser")
    parser.add_argument("--fail-once", choices=STAGES, help="inject one failure in this stage")
    parser.add_argument("-v", "--verbose", action="store_true", help="show info-level logs")
    args = parser.parse_args()
    enforce_offline()
    setup_logging(args.verbose)
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run(args))


if __name__ == "__main__":
    main()

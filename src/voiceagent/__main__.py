"""Run the voice assistant in the terminal.

uv run voiceagent                    # talk; Ctrl+C to stop (use headphones)
VOICEAGENT_BARGE_IN=true uv run voiceagent    # interrupt it by speaking; headphones only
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
            await converse(args, settings, external, toolbox)
        finally:
            toolbox.close()


async def converse(args, settings: Settings, external: list, toolbox) -> None:
    from voiceagent.agent.graph import Agent
    from voiceagent.audio.microphone import Microphone
    from voiceagent.audio.speaker import Speaker
    from voiceagent.core.workers import run_mlx, run_tts
    from voiceagent.llm.conversation import Conversation
    from voiceagent.llm.engine import LLMEngine
    from voiceagent.llm.summary import update_summary
    from voiceagent.pipeline.assistant import VoiceAssistant
    from voiceagent.stt import load_stt
    from voiceagent.tts.kokoro import KokoroTTS
    from voiceagent.vad.endpointer import Endpointer
    from voiceagent.vad.loudness import LoudnessGate
    from voiceagent.vad.silero import SileroVAD

    print("Loading models...")
    stt = await run_mlx(load_stt, settings)
    await run_mlx(stt.warm_up)
    llm = await run_mlx(LLMEngine, settings)
    for tool in external:
        toolbox.registry.register(tool)
    agent = Agent(
        llm,
        toolbox.registry,
        on_tool=lambda call, result: print(f"  [{call.name} {call.arguments}: {result.status}]"),
        on_details=print,
        fallback_call=toolbox.fallback_call,
    )
    await run_mlx(llm.warm_up, toolbox.system_prompt(), agent.tools)
    # mlx-audio prints "Creating new KokoroPipeline..." on first use. Nothing else
    # prints during start-up, so hiding stdout for these two calls hides only that.
    with contextlib.redirect_stdout(io.StringIO()):
        tts = await run_tts(KokoroTTS, settings)
        await run_tts(tts.synthesize, "Warm up.")
    vad = SileroVAD(settings)
    endpointer = Endpointer.from_settings(settings, frame_size=vad.frame_size)

    if args.fail_once:
        target = {
            "stt": (stt, "transcribe_detailed"),
            "llm": (llm, "stream"),
            "tts": (tts, "synthesize"),
        }
        fail_once(*target[args.fail_once], args.fail_once)
        print(f"The {args.fail_once} stage will fail on the first turn.")

    def show_text(who: str, text: str) -> None:
        print(f"  {who:>9}: {text}")

    def show_turn(turn) -> None:
        if turn.answered or (turn.interrupted and turn.reply):
            toolbox.save_turn(turn.user_text, turn.reply)
        if turn.ignored:
            heard = f", heard {turn.user_text!r}" if turn.user_text else ""
            print(f"  (ignored: {turn.ignored}{heard})")
        elif turn.interrupted:
            print(f"  (interrupted; you had heard: {turn.reply!r})")
        elif turn.error:
            print(f"  ({turn.error} failed, turn dropped)")
        else:
            print(
                f"  [transcript {turn.stt_s * 1000:.0f} ms,"
                f" first token {turn.first_token_s * 1000:.0f} ms,"
                f" first audio {turn.first_audio_s * 1000:.0f} ms,"
                f" remembering {len(assistant.conversation.turns)} turns]"
            )

    async with (
        Speaker(tts.sample_rate) as speaker,
        Microphone(vad.sample_rate, vad.frame_size, settings.input_device) as mic,
    ):
        conversation = Conversation(toolbox.system_prompt(), max_turns=settings.history_turns)

        def update_prompt() -> None:
            conversation.system_prompt = toolbox.system_prompt()

        toolbox.on_memory_change(update_prompt)

        async def summarise() -> None:
            await update_summary(llm, conversation, agent.tools)

        barge_in = settings.barge_in
        if barge_in and speaker.is_loudspeaker:
            barge_in = False
            print("Interrupting is off: the sound comes from the loudspeakers, so the assistant")
            print("would hear itself. Connect headphones and start again to use it.")
        assistant = VoiceAssistant(
            stt,
            agent,
            tts,
            speaker,
            conversation,
            loudness=LoudnessGate(settings.background_margin_db),
            barge_in_ms=settings.barge_in_ms if barge_in else None,
            when_idle=summarise if settings.all_tools else None,
            on_state=lambda state: print(STATE_LABELS[state]),
            on_text=show_text,
            on_turn=show_turn,
        )
        print("Ready. Speak, then pause. Ctrl+C to stop.\n")
        try:
            await assistant.run(mic, vad, endpointer)
        finally:
            print_summary(assistant.turns)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="voiceagent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--fail-once", choices=STAGES, help="inject one failure in this stage")
    parser.add_argument("-v", "--verbose", action="store_true", help="show info-level logs")
    args = parser.parse_args()
    enforce_offline()
    setup_logging(args.verbose)
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run(args))


if __name__ == "__main__":
    main()

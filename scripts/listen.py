"""Listen to the microphone and show what the VAD, the endpointer and speech recognition decide.

uv run python scripts/listen.py                 # run until Ctrl+C
uv run python scripts/listen.py --seconds 120   # false-trigger test: stay silent, type
uv run python scripts/listen.py --save          # keep each utterance in storage/utterances/
uv run python scripts/listen.py --transcribe    # also run speech recognition on every utterance

The live line shows the speech probability of the latest 32 ms frame. Every finished
utterance prints its length; with --save it is written as a WAV so you can listen to
where the endpointer cut it. Recordings stay on this machine and are git-ignored.

With --transcribe, speech recognition runs as a separate task fed by a queue, so the microphone
keeps being read while speech recognition works.
"""

import argparse
import asyncio
import contextlib
import logging
import time

from voiceagent.core.settings import PROJECT_ROOT, Settings, enforce_offline

enforce_offline()

from scipy.io import wavfile  # noqa: E402

from voiceagent.audio.microphone import Microphone  # noqa: E402
from voiceagent.core.workers import run_mlx  # noqa: E402
from voiceagent.pipeline.listener import detect_turns  # noqa: E402
from voiceagent.vad.endpointer import Discarded, Endpointer, Utterance  # noqa: E402
from voiceagent.vad.silero import SileroVAD  # noqa: E402

log = logging.getLogger("listen")
SAVE_DIR = PROJECT_ROOT / "storage" / "utterances"


async def transcribe_utterances(stt, queue: asyncio.Queue[Utterance], stats: dict) -> None:
    from voiceagent.stt.filters import rejection_reason

    while True:
        utterance = await queue.get()
        try:
            t = await run_mlx(stt.transcribe_detailed, utterance.audio)
        except Exception:
            # A failed stage must not stop the assistant: log it and keep listening.
            log.exception("speech recognition failed on a %.1f s utterance", utterance.duration_s)
            continue
        finally:
            queue.task_done()
        timing = (
            f"{t.processing_s * 1000:.0f} ms for {t.audio_s:.1f} s audio, "
            f"RTF {t.real_time_factor:.2f}, no_speech {t.no_speech_prob:.2f}, "
            f"logprob {t.avg_logprob:.2f}"
        )
        reason = rejection_reason(t)
        if reason:
            stats["rejected"] += 1
            print(f"\n  ignored ({reason}): {t.text!r}  [{timing}]")
        else:
            stats["transcripts"] += 1
            print(f"\n  you said: {t.text}  [{timing}]")


async def listen(seconds: float | None, save: bool, transcribe: bool) -> None:
    settings = Settings()
    vad = SileroVAD(settings)
    endpointer = Endpointer.from_settings(settings, frame_size=vad.frame_size)
    stats = {"utterances": 0, "discarded": 0, "transcripts": 0, "rejected": 0}
    if save:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)

    queue: asyncio.Queue[Utterance] = asyncio.Queue()
    worker = None
    if transcribe:
        from voiceagent.stt import load_stt

        print("Loading the speech recognition model...")
        stt = await run_mlx(load_stt, settings)
        await run_mlx(stt.warm_up)
        worker = asyncio.create_task(transcribe_utterances(stt, queue, stats))

    start = time.perf_counter()

    def show(prob: float, speaking: bool) -> None:
        state = "SPEAKING" if speaking else "silence "
        elapsed = time.perf_counter() - start
        print(
            f"\r{elapsed:6.1f}s  {state}  p={prob:4.2f} {'#' * int(prob * 30):<30}",
            end="",
            flush=True,
        )

    def handle(event) -> None:
        if isinstance(event, Discarded):
            stats["discarded"] += 1
            print(f"\n  discarded: only {event.speech_ms:.0f} ms of speech")
        elif isinstance(event, Utterance):
            stats["utterances"] += 1
            note = " (cut at max length)" if event.forced else ""
            print(f"\n  utterance {stats['utterances']}: {event.duration_s:.2f} s{note}")
            if save:
                path = SAVE_DIR / f"utterance_{int(time.time())}_{stats['utterances']}.wav"
                wavfile.write(path, event.sample_rate, event.audio)
                print(f"  saved {path.relative_to(PROJECT_ROOT)}")
            if transcribe:
                queue.put_nowait(event)

    print("Listening. Speak, then pause. Ctrl+C to stop.\n")
    async with Microphone(vad.sample_rate, vad.frame_size, settings.input_device) as mic:
        try:
            # asyncio.timeout(None) never fires, so this runs until Ctrl+C.
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(seconds):
                    async for event in detect_turns(mic, vad, endpointer, on_frame=show):
                        handle(event)
            if worker is not None and not queue.empty():
                print("\n\nFinishing transcriptions...")
                await asyncio.wait_for(queue.join(), timeout=30)
        finally:
            if worker is not None:
                worker.cancel()
            summary = (
                f"\n\nRan {time.perf_counter() - start:.0f} s: {stats['utterances']} "
                f"utterances, {stats['discarded']} discarded"
            )
            if transcribe:
                summary += f", {stats['transcripts']} transcribed, {stats['rejected']} ignored"
            print(
                f"{summary}, {mic.dropped_frames} frames dropped, {mic.overflows} input overflows."
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seconds", type=float, help="stop after this many seconds")
    parser.add_argument("--save", action="store_true", help="save utterances as WAV files")
    parser.add_argument(
        "--transcribe", action="store_true", help="run speech recognition on utterances"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="\n%(levelname)s %(name)s: %(message)s")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(listen(args.seconds, args.save, args.transcribe))


if __name__ == "__main__":
    main()

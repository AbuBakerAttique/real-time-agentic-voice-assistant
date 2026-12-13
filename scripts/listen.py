"""Listen to the microphone and show what the VAD and endpointer decide.

uv run python scripts/listen.py                 # run until Ctrl+C
uv run python scripts/listen.py --seconds 120   # false-trigger test: stay silent, type
uv run python scripts/listen.py --save          # keep each utterance in storage/utterances/

The live line shows the speech probability of the latest 32 ms frame. Every finished
utterance prints its length; with --save it is written as a WAV so you can listen to
where the endpointer cut it. Recordings stay on this machine and are git-ignored.
"""

import argparse
import asyncio
import contextlib
import time

from voiceagent.core.settings import PROJECT_ROOT, Settings, enforce_offline

enforce_offline()

import numpy as np  # noqa: E402
from scipy.io import wavfile  # noqa: E402

from voiceagent.audio.microphone import Microphone  # noqa: E402
from voiceagent.vad.endpointer import Discarded, Endpointer, Utterance  # noqa: E402
from voiceagent.vad.silero import SileroVAD  # noqa: E402

SAVE_DIR = PROJECT_ROOT / "storage" / "utterances"


async def listen(seconds: float | None, save: bool) -> None:
    settings = Settings()
    vad = SileroVAD(settings)
    endpointer = Endpointer.from_settings(settings, frame_size=vad.frame_size)
    counts = {"utterances": 0, "discarded": 0}
    loudest = 0.0
    vad_ms = 0.0
    frames = 0
    start = time.perf_counter()
    if save:
        SAVE_DIR.mkdir(parents=True, exist_ok=True)

    print("Listening. Speak, then pause. Ctrl+C to stop.\n")
    async with Microphone(vad.sample_rate, vad.frame_size, settings.input_device) as mic:
        try:
            async for frame in mic:
                frames += 1
                loudest = max(loudest, float(np.abs(frame).max()))
                # Silero takes well under 1 ms a frame on the CPU, so it runs inline on the
                # event loop instead of in a thread.
                t = time.perf_counter()
                prob = vad.probability(frame)
                vad_ms += (time.perf_counter() - t) * 1000
                event = endpointer.push(frame, prob)

                elapsed = time.perf_counter() - start
                if frames == 32 and loudest == 0.0:
                    print(
                        "\nThe microphone gives only exact zeros. macOS has probably blocked it:\n"
                        "System Settings > Privacy & Security > Microphone, allow your terminal "
                        "or VS Code, then restart it."
                    )
                state = "SPEAKING" if endpointer.speaking else "silence "
                bar = "#" * int(prob * 30)
                print(f"\r{elapsed:6.1f}s  {state}  p={prob:4.2f} {bar:<30}", end="", flush=True)

                if isinstance(event, Discarded):
                    counts["discarded"] += 1
                    print(f"\n  discarded: only {event.speech_ms:.0f} ms of speech")
                elif isinstance(event, Utterance):
                    counts["utterances"] += 1
                    note = " (cut at max length)" if event.forced else ""
                    print(f"\n  utterance {counts['utterances']}: {event.duration_s:.2f} s{note}")
                    if save:
                        path = SAVE_DIR / f"utterance_{int(time.time())}_{counts['utterances']}.wav"
                        wavfile.write(path, event.sample_rate, event.audio)
                        print(f"  saved {path.relative_to(PROJECT_ROOT)}")

                if seconds is not None and elapsed >= seconds:
                    break
        finally:
            print(
                f"\n\nRan {time.perf_counter() - start:.0f} s: {counts['utterances']} utterances, "
                f"{counts['discarded']} discarded, VAD {vad_ms / max(frames, 1):.2f} ms a frame, "
                f"{mic.dropped_frames} frames dropped, {mic.overflows} input overflows."
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seconds", type=float, help="stop after this many seconds")
    parser.add_argument("--save", action="store_true", help="save utterances as WAV files")
    args = parser.parse_args()
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(listen(args.seconds, args.save))


if __name__ == "__main__":
    main()

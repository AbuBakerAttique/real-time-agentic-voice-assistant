"""How fast does the assistant stop when the user starts to speak?

    uv run python benchmarks/stop_time.py settings   # compare values of barge_in_ms, no models
    uv run python benchmarks/stop_time.py live       # 40 interruptions of the whole assistant

`live --seed N` takes other sentences. The first run (200 ms, seed 2) missed the target, so the
setting was lowered to 160 ms and checked again with seed 3.

The voices are LibriSpeech recordings: one sentence from each of the 40 speakers, another one
for `live` than for `settings`. The clock runs from the start of the voice to the moment the
speaker is told to stop. Target: p95 below 300 ms.

The voice starts at the first 10 ms that are at most 20 dB quieter than the loudest 10 ms. A first
version started the clock at the first sample above 2% of the peak. In 12 of 40 clips that was a
breath or room noise up to half a second before the first word. `settings` reports both.

`settings` also plays five minutes each of kitchen and cafeteria noise, 15 dB quieter than the
user, and counts how often noise alone would have interrupted. Coughs are not tested.

`live` asks for a story in real time and interrupts it 0.2 to 3 s after it starts to speak. It
also measures how long the LLM and Kokoro then still keep their threads busy. Not included: the
delay of the microphone and of the headphones, which is larger with Bluetooth.
"""

import argparse
import asyncio
import contextlib
import io
import json
import time

import numpy as np
from common import save, summarise
from end_to_end import FRAME, FRAME_S, QUESTION_VOICE, trim
from speech_data import NOISES, RATE, librispeech, noise

from voiceagent.core.settings import Settings, enforce_offline

enforce_offline()

CHOICES = (100, 130, 160, 200, 250)
QUESTION = "Tell me a long story about a dragon and a lost city."
NOISE_GAP_DB = 15


def in_frames(audio: np.ndarray, offset: int) -> np.ndarray:
    """Frames in which the audio starts `offset` samples into the first one."""
    padded = np.concatenate([np.zeros(offset, np.float32), audio])
    return np.pad(padded, (0, -len(padded) % FRAME)).reshape(-1, FRAME)


def voice_start(audio: np.ndarray) -> int:
    window = RATE // 100
    power = np.mean(audio[: len(audio) // window * window].reshape(-1, window) ** 2, axis=1)
    return int(np.flatnonzero(power >= power.max() / 100)[0]) * window


def faint(rng: np.random.Generator, frames: int) -> np.ndarray:
    return (rng.standard_normal((frames, FRAME)) * 0.0005).astype(np.float32)


def compare_settings() -> None:
    from voiceagent.vad.endpointer import Endpointer
    from voiceagent.vad.loudness import LoudnessGate, speech_level
    from voiceagent.vad.silero import SileroVAD

    vad, settings, rng = SileroVAD(), Settings(), np.random.default_rng(0)
    clips = librispeech(1, seed=1)
    times: dict[int, list[float]] = {ms: [] for ms in CHOICES}
    from_any_sound: dict[int, list[float]] = {ms: [] for ms in CHOICES}
    missed = dict.fromkeys(CHOICES, 0)
    for clip in clips:
        offset = int(rng.integers(FRAME))
        words = trim(clip.audio)[: 2 * RATE]
        began = voice_start(words) * 1000 / RATE
        speech = in_frames(words, offset)
        quiet = faint(rng, 30)
        vad.reset()
        endpointer = Endpointer.from_settings(settings, frame_size=FRAME)
        waiting = set(CHOICES)
        for n, frame in enumerate([*quiet, *(speech + faint(rng, len(speech)))]):
            endpointer.push(frame, vad.probability(frame))
            for ms in [m for m in waiting if endpointer.voiced_ms >= m]:
                waiting.remove(ms)
                if n < len(quiet):
                    raise RuntimeError(f"triggered before {clip.id} began")
                after = ((n + 1 - len(quiet)) * FRAME - offset) * 1000 / RATE
                from_any_sound[ms].append(after)
                times[ms].append(after - began)
        for ms in waiting:
            missed[ms] += 1

    false = {ms: dict.fromkeys(NOISES, 0) for ms in CHOICES}
    for kind in NOISES:
        audio = noise(kind)
        audio = audio * 10 ** ((-25.0 - NOISE_GAP_DB - speech_level(audio)) / 20)
        for ms in CHOICES:
            gate = LoudnessGate(settings.background_margin_db)
            gate.learn(-25.0)
            vad.reset()
            endpointer = Endpointer.from_settings(settings, frame_size=FRAME)
            counted = False  # once per utterance
            for i in range(0, len(audio) - FRAME + 1, FRAME):
                frame = audio[i : i + FRAME].astype(np.float32)
                endpointer.push(frame, vad.probability(frame))
                if not endpointer.speaking:
                    counted = False
                elif (
                    not counted
                    and endpointer.voiced_ms >= ms
                    and not gate.too_quiet(speech_level(endpointer.audio_so_far))
                ):
                    false[ms][kind] += 1
                    counted = True
    results = [
        {
            "barge_in_ms": ms,
            "stop_ms": summarise(times[ms]),
            "stop_ms_from_any_sound": summarise(from_any_sound[ms]),
            "stopped_before_the_voice": sum(t < 0 for t in times[ms]),
            "missed_in_first_2_s": missed[ms],
            "false_stops_in_5_min": false[ms],
        }
        for ms in CHOICES
    ]
    for row in results:
        print(json.dumps(row))
    print(f"Saved {save('stop_time_settings', {'results': results})}")


class TimedSpeaker:
    """Silent, but takes as long as real playback, and notes when it is told to stop."""

    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.ends = 0.0
        self.queued = 0
        self.stopped_at: float | None = None
        self.stopped = asyncio.Event()

    @property
    def played_samples(self) -> int:
        left = max(0.0, self.ends - time.perf_counter())
        return self.queued - round(left * self.sample_rate)

    def play(self, audio: np.ndarray) -> None:
        self.ends = max(self.ends, time.perf_counter()) + len(audio) / self.sample_rate
        self.queued += len(audio)

    def stop(self) -> None:
        if self.stopped_at is None:
            self.stopped_at = time.perf_counter()
            self.stopped.set()
        self.queued, self.ends = self.played_samples, 0.0

    async def drained(self) -> None:
        while (left := self.ends - time.perf_counter()) > 0:  # noqa: ASYNC110
            await asyncio.sleep(left)


class Microphone:
    """Hands over each frame at the moment its last sample would have been recorded."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.frames: list[np.ndarray] = []
        self.offset: int | None = None
        self.silent = 0  # samples before the voice starts
        self.voice_began = 0.0
        self.next = time.perf_counter()

    def say(self, audio: np.ndarray) -> None:
        self.offset = int(self.rng.integers(FRAME))
        self.silent = voice_start(audio)
        self.frames = list(in_frames(audio, self.offset))

    def __aiter__(self):
        return self

    async def __anext__(self) -> np.ndarray:
        self.next += FRAME_S
        await asyncio.sleep(max(0.0, self.next - time.perf_counter()))
        quiet = faint(self.rng, 1)[0]
        if not self.frames:
            return quiet
        if self.offset is not None:
            self.voice_began = self.next - FRAME_S + (self.offset + self.silent) / RATE
            self.offset = None
        return self.frames.pop(0) + quiet


async def interrupt_live(seed: int) -> None:
    from voiceagent.agent.graph import Agent
    from voiceagent.audio.resample import resample
    from voiceagent.core.workers import run_mlx, run_tts
    from voiceagent.llm.conversation import Conversation
    from voiceagent.llm.engine import LLMEngine
    from voiceagent.llm.prompts import AGENT_SYSTEM_PROMPT
    from voiceagent.pipeline.assistant import State, VoiceAssistant
    from voiceagent.stt import load_stt
    from voiceagent.tools import default_registry
    from voiceagent.tts.kokoro import KokoroTTS
    from voiceagent.vad.endpointer import Endpointer
    from voiceagent.vad.loudness import LoudnessGate, speech_level
    from voiceagent.vad.silero import SileroVAD

    clips = librispeech(1, seed=seed)
    settings, rng = Settings(temperature=0.0), np.random.default_rng(0)
    stt = await run_mlx(load_stt, settings)
    await run_mlx(stt.warm_up)
    llm = await run_mlx(LLMEngine, settings)
    agent = Agent(llm, default_registry())
    await run_mlx(llm.warm_up, AGENT_SYSTEM_PROMPT, agent.tools)
    with contextlib.redirect_stdout(io.StringIO()):
        tts = await run_tts(KokoroTTS, settings)
        tts.settings = settings.model_copy(update={"tts_voice": QUESTION_VOICE})
        spoken = await run_tts(tts.synthesize, QUESTION)
        tts.settings = settings
    question = trim(resample(spoken, tts.sample_rate, RATE))
    level = speech_level(question)
    vad = SileroVAD()

    rows = []
    for clip in clips:
        # The same person asks and interrupts, so both are equally loud.
        words = trim(clip.audio)[: 2 * RATE]
        words = np.clip(words * 10 ** ((level - speech_level(words)) / 20), -1, 1)
        vad.reset()
        mic, speaker = Microphone(rng), TimedSpeaker(tts.sample_rate)
        assistant = VoiceAssistant(
            stt,
            agent,
            tts,
            speaker,
            Conversation(AGENT_SYSTEM_PROMPT),
            loudness=LoudnessGate(settings.background_margin_db),
            barge_in_ms=settings.barge_in_ms,
        )
        endpointer = Endpointer.from_settings(settings, frame_size=FRAME)
        task = asyncio.create_task(assistant.run(mic, vad, endpointer))
        delay = float(rng.uniform(0.2, 3.0))
        row = {"clip": clip.id, "after_s": round(delay, 2), "stop_ms": None}
        try:
            await asyncio.sleep(0.3)
            mic.say(question)
            async with asyncio.timeout(30):
                while assistant.state != State.SPEAKING:  # noqa: ASYNC110
                    await asyncio.sleep(0.005)
            await asyncio.sleep(delay)
            mic.say(words)
            async with asyncio.timeout(3):
                await speaker.stopped.wait()
            row["stop_ms"] = round((speaker.stopped_at - mic.voice_began) * 1000, 1)

            async def free_after(run, speaker=speaker) -> float:
                await run(lambda: None)
                return round((time.perf_counter() - speaker.stopped_at) * 1000, 1)

            row["llm_free_ms"], row["tts_free_ms"] = await asyncio.gather(
                free_after(run_mlx), free_after(run_tts)
            )
        except TimeoutError:
            row["state"] = str(assistant.state)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        rows.append(row)
        print(row, flush=True)

    good = [r for r in rows if r["stop_ms"] is not None]
    summary = {
        "barge_in_ms": settings.barge_in_ms,
        "seed": seed,
        "interruptions": len(rows),
        "stopped": len(good),
        "stopped_before_the_voice": sum(r["stop_ms"] < 0 for r in good),
        "within_300_ms": sum(r["stop_ms"] <= 300 for r in good),
        **{k: summarise([r[k] for r in good]) for k in ("stop_ms", "llm_free_ms", "tts_free_ms")},
    }
    print(json.dumps(summary, indent=1))
    path = save(f"stop_time_live_{settings.barge_in_ms}ms", {"summary": summary, "samples": rows})
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("part", choices=("settings", "live"))
    parser.add_argument("--seed", type=int, default=3, help="which sentences `live` uses")
    args = parser.parse_args()
    if args.part == "settings":
        compare_settings()
    else:
        asyncio.run(interrupt_live(args.seed))


if __name__ == "__main__":
    main()

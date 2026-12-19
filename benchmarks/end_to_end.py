r"""End-to-end latency and memory of the whole voice pipeline.

    uv run python benchmarks/end_to_end.py                                # without tools
    uv run python benchmarks/end_to_end.py --tools --label tools_chat     # same questions
    uv run python benchmarks/end_to_end.py --tools --label tools_used \
        --questions benchmarks/latency_tool_conversations.json            # mostly need a tool

Three scripted 16-turn conversations (48 questions) are played into the real pipeline at
real-time speed: VAD, end-of-turn detection, loudness check, speech recognition, LLM,
sentence chunker and Kokoro, all loaded together, plus the embedding model.

The clock runs from the last audible sound of the question to the first reply audio being
handed to the speaker. That includes the end-of-turn pause (end_silence_ms).

Differences from real use: the questions are spoken by a Kokoro voice over faint noise,
the reply is not played aloud (so the next question comes sooner), and the delay of the
microphone and speaker hardware is not included. Temperature is 0.

With --tools the LLM is the agent with its real tools, reading this repository. create_note is
not measured, because its first audio is a question and the rest waits for the user.
"""

import argparse
import asyncio
import contextlib
import io
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
from common import save, summarise

from voiceagent.core.settings import Settings, enforce_offline

enforce_offline()

CONVERSATIONS = Path(__file__).parent / "latency_conversations.json"
QUESTION_VOICE = "am_michael"
FRAME = 512
FRAME_S = FRAME / 16_000


class SilentSpeaker:
    """Takes the audio like the real speaker, but only notes when the first piece came."""

    played_samples = 0  # only needed when the user interrupts, which does not happen here

    def __init__(self):
        self.first_play: float | None = None

    def play(self, audio: np.ndarray) -> None:
        if self.first_play is None:
            self.first_play = time.perf_counter()

    def stop(self) -> None:
        pass

    async def drained(self) -> None:
        pass


class ScriptedMicrophone:
    """Delivers a 32 ms frame every 32 ms: the current question, otherwise faint noise."""

    def __init__(self):
        self._frames: list[np.ndarray] = []
        self._next = time.perf_counter()
        self._rng = np.random.default_rng(0)
        self.speech_end: float | None = None

    def say(self, audio: np.ndarray) -> None:
        padded = np.pad(audio, (0, -len(audio) % FRAME))
        self._frames = list(padded.reshape(-1, FRAME))
        self.speech_end = None

    def __aiter__(self):
        return self

    async def __anext__(self) -> np.ndarray:
        self._next += FRAME_S
        await asyncio.sleep(max(0.0, self._next - time.perf_counter()))
        noise = (self._rng.standard_normal(FRAME) * 0.0005).astype(np.float32)
        if not self._frames:
            return noise
        frame = self._frames.pop(0)
        if not self._frames:
            self.speech_end = time.perf_counter()
        return frame + noise


def trim(audio: np.ndarray) -> np.ndarray:
    """Cut silence at both ends, so that the question ends with its last audible sound."""
    loud = np.flatnonzero(np.abs(audio) > 0.02 * np.abs(audio).max())
    return audio[loud[0] : loud[-1] + 1]


def peak_memory_gb() -> float | None:
    """The peak 'physical footprint' macOS reports, which includes GPU memory."""
    result = subprocess.run(
        ["vmmap", "--summary", str(os.getpid())], capture_output=True, text=True, timeout=120
    )
    match = re.search(r"Physical footprint \(peak\):\s+([\d.]+)([MG])", result.stdout)
    if not match:
        return None
    return round(float(match[1]) / (1 if match[2] == "G" else 1024), 2)


async def run(label: str, with_tools: bool, conversations: list[list[str]]) -> None:
    import mlx.core as mx

    from voiceagent.agent.graph import Agent
    from voiceagent.audio.resample import resample
    from voiceagent.core.workers import run_mlx, run_tts
    from voiceagent.llm.conversation import Conversation
    from voiceagent.llm.engine import LLMEngine
    from voiceagent.llm.prompts import AGENT_SYSTEM_PROMPT, VOICE_SYSTEM_PROMPT
    from voiceagent.memory.embeddings import Embedder
    from voiceagent.pipeline.assistant import State, VoiceAssistant
    from voiceagent.stt import load_stt
    from voiceagent.tools import default_registry
    from voiceagent.tts.kokoro import KokoroTTS
    from voiceagent.vad.endpointer import Endpointer
    from voiceagent.vad.loudness import LoudnessGate
    from voiceagent.vad.silero import SileroVAD

    settings = Settings(temperature=0.0)
    stt = await run_mlx(load_stt, settings)
    await run_mlx(stt.warm_up)
    llm = await run_mlx(LLMEngine, settings)
    used: list[dict] = []  # tool calls of the current turn
    agent = Agent(
        llm,
        default_registry(),
        on_tool=lambda call, result: used.append({"tool": call.name, "status": str(result.status)}),
    )
    brain = agent if with_tools else llm
    system_prompt = AGENT_SYSTEM_PROMPT if with_tools else VOICE_SYSTEM_PROMPT
    tools = agent.tools if with_tools else None
    with contextlib.redirect_stdout(io.StringIO()):
        tts = await run_tts(KokoroTTS, settings)
        await run_tts(tts.synthesize, "Warm up.")
    embedder = Embedder(settings)
    embedder.embed(["Warm up."])
    vad = SileroVAD(settings)

    tts.settings = settings.model_copy(update={"tts_voice": QUESTION_VOICE})
    spoken = [
        [
            trim(resample(await run_tts(tts.synthesize, q), tts.sample_rate, 16_000))
            for q in questions
        ]
        for questions in conversations
    ]
    tts.settings = settings

    rows: list[dict] = []
    for c, questions in enumerate(conversations):
        # A fresh start-up for each conversation, as when the app is opened.
        await run_mlx(llm.warm_up, system_prompt, tools)
        mic, speaker = ScriptedMicrophone(), SilentSpeaker()
        assistant = VoiceAssistant(
            stt,
            brain,
            tts,
            speaker,
            Conversation(system_prompt, max_turns=settings.history_turns),
            loudness=LoudnessGate(settings.background_margin_db),
        )
        endpointer = Endpointer.from_settings(settings, frame_size=FRAME)
        task = asyncio.create_task(assistant.run(mic, vad, endpointer))
        for turn, question in enumerate(questions, start=1):
            await asyncio.sleep(0.6)
            used.clear()
            before, speaker.first_play = len(assistant.turns), None
            mic.say(spoken[c][turn - 1])
            deadline = time.perf_counter() + 60
            while (
                len(assistant.turns) == before
                or mic.speech_end is None
                or assistant.state != State.LISTENING
            ):
                if task.done() or time.perf_counter() > deadline:
                    raise RuntimeError(f"no answer to {question!r}")
                await asyncio.sleep(0.005)
            records = assistant.turns[before:]
            record = records[0]
            valid = len(records) == 1 and record.answered and speaker.first_play is not None
            latency = speaker.first_play - mic.speech_end if valid else None
            if latency is not None and latency < 0:  # cut off before the question ended
                valid, latency = False, None
            rows.append(
                {
                    "conversation": c,
                    "turn": turn,
                    "question": question,
                    "heard": record.user_text,
                    "reply": record.reply,
                    "tools": list(used),
                    "valid": valid,
                    "end_to_end_ms": round(latency * 1000) if valid else None,
                    "transcript_ms": round(record.stt_s * 1000, 1),
                    "llm_first_token_ms": round((record.first_token_s - record.stt_s) * 1000, 1),
                    "first_audio_after_turn_end_ms": round(record.first_audio_s * 1000, 1),
                }
            )
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        print(f"conversation {c + 1} done", flush=True)

    good = [r for r in rows if r["valid"]]

    def stage(key: str, items: list[dict]) -> dict | None:
        return summarise([r[key] for r in items]) if items else None

    for r in good:
        r["turn_end_detection_ms"] = round(
            r["end_to_end_ms"] - r["first_audio_after_turn_end_ms"], 1
        )
        r["first_sentence_and_speech_ms"] = round(
            r["first_audio_after_turn_end_ms"] - r["transcript_ms"] - r["llm_first_token_ms"], 1
        )
    summary = {
        "questions": len(rows),
        "answered_normally": len(good),
        "end_to_end_ms": stage("end_to_end_ms", good),
        "of_which": {
            key: stage(key, good)
            for key in (
                "turn_end_detection_ms",
                "transcript_ms",
                "llm_first_token_ms",
                "first_sentence_and_speech_ms",
            )
        },
        "end_to_end_ms_without_tool_call": stage(
            "end_to_end_ms", [r for r in good if not r["tools"]]
        ),
        "end_to_end_ms_with_tool_call": stage("end_to_end_ms", [r for r in good if r["tools"]]),
        "first_turns_llm_first_token_ms": [r["llm_first_token_ms"] for r in rows if r["turn"] == 1],
        "peak_process_memory_gb": peak_memory_gb(),
        "peak_mlx_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
    }
    path = save(f"end_to_end_{label}", {"summary": summary, "samples": rows})
    print(json.dumps(summary, indent=1))
    for r in rows:
        if not r["valid"]:
            print("not counted:", r)
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--label", default="latest", help="name of the result file")
    parser.add_argument("--tools", action="store_true", help="answer with the agent and its tools")
    parser.add_argument("--questions", type=Path, default=CONVERSATIONS)
    args = parser.parse_args()
    asyncio.run(run(args.label, args.tools, json.loads(args.questions.read_text())))


if __name__ == "__main__":
    main()

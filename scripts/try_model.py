"""Try one model at a time and see what it does.

uv run python scripts/try_model.py tts "Hello there"
uv run python scripts/try_model.py vad
uv run python scripts/try_model.py stt
uv run python scripts/try_model.py llm "What is a chat template?"
uv run python scripts/try_model.py tool "Remind me to call Sam, save it as a note"
uv run python scripts/try_model.py embed "I like Python" "Which language do I prefer?"
"""

import argparse
import asyncio
import time

from voiceagent.core.settings import PROJECT_ROOT, Settings, enforce_offline

enforce_offline()

import numpy as np  # noqa: E402
from scipy.io import wavfile  # noqa: E402

WAV = PROJECT_ROOT / "storage" / "try.wav"


def ask_on_terminal(question: str) -> bool:
    return input(f"\n{question} [y/N] ").strip().lower() in ("y", "yes")


def run_with_tools(llm, text: str) -> None:
    """One round: the LLM proposes calls, code checks and runs them, the LLM answers."""
    from voiceagent.llm.tool_calls import parse_tool_calls
    from voiceagent.tools import default_registry

    async def approve(tool, args) -> bool:
        return await asyncio.to_thread(ask_on_terminal, tool.approval_question(args))

    registry = default_registry()
    tools = registry.schemas()
    messages = [{"role": "user", "content": text}]
    reply = llm.generate(messages, tools=tools)
    calls = parse_tool_calls(reply)
    if not calls:
        print("No tool call. Reply:", reply)
        return
    requested = [call.model_dump() for call in calls]
    messages.append({"role": "assistant", "content": "", "tool_calls": requested})
    for call in calls:
        print("The LLM asks for:", call.name, call.arguments)
        result = asyncio.run(registry.execute(call, approve))
        print("Result:", result.for_llm())
        messages.append({"role": "tool", "content": result.for_llm()})
    print("Reply:", llm.generate(messages, tools=tools))


def load_audio() -> np.ndarray:
    from voiceagent.audio.resample import resample

    if not WAV.exists():
        raise SystemExit("No audio yet. Run first: scripts/try_model.py tts 'some sentence'")
    rate, audio = wavfile.read(WAV)
    return resample(audio, rate, 16_000)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", choices=["tts", "vad", "stt", "llm", "tool", "embed"])
    parser.add_argument("text", nargs="*")
    args = parser.parse_args()
    text = args.text[0] if args.text else "Please create a note about the meeting tomorrow."
    start = time.perf_counter()

    if args.model == "tts":
        from voiceagent.tts.kokoro import KokoroTTS

        tts = KokoroTTS()
        audio = tts.synthesize(text)
        WAV.parent.mkdir(exist_ok=True)
        wavfile.write(WAV, tts.sample_rate, audio)
        print(f"{len(audio) / tts.sample_rate:.1f} s of speech saved. Listen: afplay {WAV}")

    elif args.model == "vad":
        from voiceagent.vad.silero import SileroVAD

        probs = SileroVAD().probabilities(load_audio())
        print("Speech probability, one line per quarter second:")
        for i in range(0, len(probs), 8):
            p = sum(probs[i : i + 8]) / len(probs[i : i + 8])
            print(f"{i * 0.032:5.2f}s  {p:4.2f}  {'#' * int(p * 30)}")

    elif args.model == "stt":
        from voiceagent.stt import load_stt

        print("Heard:", load_stt(Settings()).transcribe(load_audio()))

    elif args.model in ("llm", "tool"):
        from voiceagent.llm.engine import LLMEngine

        llm = LLMEngine()
        if args.model == "tool":
            run_with_tools(llm, text)
            return
        start = time.perf_counter()
        first = None
        for piece in llm.stream([{"role": "user", "content": text}]):
            first = first or time.perf_counter() - start
            print(piece, end="", flush=True)
        print(f"\n\nFirst token after {first:.2f} s")

    else:
        from voiceagent.memory.embeddings import Embedder

        texts = args.text or ["I like Python", "Which language do I prefer?", "It is raining"]
        vectors = Embedder().embed(texts)
        print(f"Each text became {vectors.shape[1]} numbers. Similarity to '{texts[0]}':")
        for t, v in zip(texts[1:], vectors[1:], strict=True):
            print(f"  {vectors[0] @ v:.2f}  {t}")

    print(f"Total time: {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()

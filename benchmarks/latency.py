"""Latency of the LLM and of Kokoro, each measured alone.

    uv run python benchmarks/latency.py llm --label baseline
    uv run python benchmarks/latency.py tts

llm: three 16-turn conversations (48 samples) with the real system prompt and history
     limit. The history grows with the model's own replies, at temperature 0 so that a
     repeat gives the same conversation.
tts: every sentence of those replies, up to 60.

These are not end-to-end numbers: no microphone, no Whisper, nothing else on the GPU.
The conversations are for timing only and must not be reused for training or testing.
"""

import argparse
import json
import time
from pathlib import Path

from common import RESULTS, save, summarise

from voiceagent.core.settings import Settings, enforce_offline

enforce_offline()

CONVERSATIONS = Path(__file__).parent / "latency_conversations.json"


def bench_llm(label: str) -> None:
    import mlx.core as mx

    from voiceagent.llm.conversation import Conversation
    from voiceagent.llm.engine import LLMEngine
    from voiceagent.llm.prompts import VOICE_SYSTEM_PROMPT

    settings = Settings()
    llm = LLMEngine(settings)
    llm.warm_up()
    rows = []
    for c, questions in enumerate(json.loads(CONVERSATIONS.read_text())):
        conversation = Conversation(VOICE_SYSTEM_PROMPT, max_turns=settings.history_turns)
        for turn, question in enumerate(questions, start=1):
            messages = conversation.messages_for(question)
            prompt_tokens = len(
                llm.tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, return_dict=False
                )
            )
            start, first, pieces = time.perf_counter(), 0.0, []
            for piece in llm.stream(messages, temperature=0.0):
                first = first or time.perf_counter() - start
                pieces.append(piece)
            generating = time.perf_counter() - start - first
            reply = "".join(pieces).strip()
            conversation.commit(question, reply)
            rows.append(
                {
                    "conversation": c,
                    "turn": turn,
                    "prompt_tokens": prompt_tokens,
                    "first_token_ms": round(first * 1000, 1),
                    "tokens": len(pieces),
                    "tokens_per_s": round((len(pieces) - 1) / generating, 1),
                    "reply": reply,
                }
            )
    by_turn = {
        t: round(sum(r["first_token_ms"] for r in rows if r["turn"] == t) / 3)
        for t in (1, 4, 8, 12, 13, 14, 16)
    }
    speeds = [r["tokens_per_s"] for r in rows if r["tokens"] >= 10]
    summary = {
        "first_token_ms": summarise([r["first_token_ms"] for r in rows]),
        "mean_first_token_ms_by_turn": by_turn,
        "tokens_per_s": {**summarise(speeds), "min": min(speeds)},
        "max_prompt_tokens": max(r["prompt_tokens"] for r in rows),
        "peak_mlx_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
    }
    path = save(f"latency_llm_{label}", {"label": label, "summary": summary, "samples": rows})
    print(json.dumps(summary, indent=1), f"\nSaved {path}")


def bench_tts() -> None:
    import mlx.core as mx

    from voiceagent.tts.chunker import SentenceChunker
    from voiceagent.tts.kokoro import KokoroTTS

    source = RESULTS / "latency_llm_baseline.json"
    if not source.exists():
        raise SystemExit("Run first: benchmarks/latency.py llm --label baseline")
    sentences = []
    for sample in json.loads(source.read_text())["samples"]:
        chunker = SentenceChunker()
        sentences += chunker.push(sample["reply"]) + chunker.flush()
    sentences = sentences[:60]

    tts = KokoroTTS()
    for text in sentences[:3]:
        tts.synthesize(text)  # warm-up, not measured
    rows = []
    for text in sentences:
        start = time.perf_counter()
        audio = tts.synthesize(text)
        seconds = time.perf_counter() - start
        rows.append(
            {
                "characters": len(text),
                "ms": round(seconds * 1000, 1),
                "audio_s": round(len(audio) / tts.sample_rate, 2),
            }
        )
    summary = {
        "sentence_ms": summarise([r["ms"] for r in rows]),
        "real_time_factor": summarise([r["ms"] / 1000 / r["audio_s"] for r in rows], 3),
        "peak_mlx_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
    }
    path = save("latency_tts", {"summary": summary, "samples": rows})
    print(json.dumps(summary, indent=1), f"\nSaved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stage", choices=["llm", "tts"])
    parser.add_argument("--label", default="baseline", help="name of the LLM result file")
    args = parser.parse_args()
    if args.stage == "llm":
        bench_llm(args.label)
    else:
        bench_tts()


if __name__ == "__main__":
    main()

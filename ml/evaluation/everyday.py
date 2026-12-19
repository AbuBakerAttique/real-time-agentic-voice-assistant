"""Does the assistant leave its tools alone in ordinary conversations?

    uv run --no-sync python -m ml.evaluation.everyday
    uv run --no-sync python -m ml.evaluation.everyday --adapter models/adapters/v2/best

Eight conversations of eight turns (eval_sets/everyday_conversations.json) that need none of the
five tools. They were written after v2 searched the project files in 14 of 16 turns of a cooking
conversation in the speed test, and before any model was run on them. Typed, temperature 0, with
the standard prompt and the real tools; saving a note is always refused. Only tool calls are
counted, not whether the answers are good.
"""

import argparse
import asyncio
import json
from pathlib import Path

from voiceagent.core.settings import PROJECT_ROOT, Settings, enforce_offline

enforce_offline()

QUESTIONS = PROJECT_ROOT / "eval_sets" / "everyday_conversations.json"
RESULTS = PROJECT_ROOT / "ml/evaluation/results/everyday"


async def run(adapter: Path | None) -> None:
    from voiceagent.agent.graph import Agent
    from voiceagent.core.workers import run_mlx
    from voiceagent.llm.conversation import Conversation
    from voiceagent.llm.engine import LLMEngine
    from voiceagent.llm.prompts import AGENT_SYSTEM_PROMPT
    from voiceagent.pipeline.responder import stream_reply
    from voiceagent.tools import default_registry

    used: list[str] = []
    llm = await run_mlx(LLMEngine, Settings(temperature=0.0, llm_adapter=adapter))
    agent = Agent(llm, default_registry(), on_tool=lambda call, result: used.append(call.name))

    async def refuse(question: str) -> bool:
        return False

    rows = []
    for number, turns in enumerate(json.loads(QUESTIONS.read_text())):
        conversation = Conversation(AGENT_SYSTEM_PROMPT)
        for text in turns:
            used.clear()
            reply = "".join([p async for p in stream_reply(agent, conversation, text, ask=refuse)])
            rows.append({"conversation": number, "user": text, "reply": reply, "tools": [*used]})
    wrong = [r for r in rows if r["tools"]]
    summary = {
        "model": "v2" if adapter else "original",
        "turns": len(rows),
        "turns_with_a_tool": len(wrong),
        "conversations_with_a_tool": len({r["conversation"] for r in wrong}),
        "words_per_reply": round(sum(len(r["reply"].split()) for r in rows) / len(rows), 1),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{summary['model']}.json"
    path.write_text(json.dumps({"summary": summary, "turns": rows}, indent=1) + "\n")
    print(json.dumps(summary))
    for r in wrong:
        print(r["conversation"], r["user"], r["tools"], "->", r["reply"][:120])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--adapter", type=Path)
    asyncio.run(run(parser.parse_args().adapter))


if __name__ == "__main__":
    main()

"""Let the model answer an evaluation set. Scores are calculated later by `ml.evaluation.report`.

    uv run --no-sync python -m ml.evaluation.run --set valid     # trial run
    uv run --no-sync python -m ml.evaluation.run --set test      # the frozen test set
    uv run --no-sync python -m ml.evaluation.run --set valid --conditions C E \\
        --adapter models/adapters/v1/best                        # the fine-tuned model

It can be stopped with Ctrl+C at any time. The same command continues where it stopped.
"""

import argparse
import asyncio
import contextlib
import hashlib
import json
import subprocess
import time
from pathlib import Path

from ml.data.example import TrainExample
from ml.evaluation.environment import make_registry
from ml.evaluation.scoring import Call, Prediction, says_no
from ml.evaluation.test_set import SETS, Category, Example, load_frozen
from voiceagent.core.settings import PROJECT_ROOT, Settings, enforce_offline
from voiceagent.llm.prompts import AGENT_SYSTEM_PROMPT
from voiceagent.llm.tool_calls import ToolCallFilter, parse_tool_calls
from voiceagent.tools.base import ToolError

RESULTS = PROJECT_ROOT / "ml/evaluation/results"
# The validation file of each version of the training data
VALID = {
    "valid": PROJECT_ROOT / "data/processed/v1/valid.jsonl",
    "valid2": PROJECT_ROOT / "data/processed/v2/valid.jsonl",
}
MINIMAL_PROMPT = "You are a helpful voice assistant."
# condition -> (system prompt, with the agent loop, with the fine-tuned model)
CONDITIONS = {
    "A": (MINIMAL_PROMPT, False, False),
    "B": (AGENT_SYSTEM_PROMPT, False, False),
    "C": (MINIMAL_PROMPT, False, True),
    "D": (AGENT_SYSTEM_PROMPT, True, False),
    "E": (AGENT_SYSTEM_PROMPT, True, True),
}
_CATEGORIES = {
    "answer": Category.NO_TOOL,
    "remark": Category.NO_TOOL,
    "clarify": Category.CLARIFY,
    "ask_back": Category.CLARIFY,
    "ask_then_do": Category.MULTI_TURN,
    "unsupported": Category.UNSUPPORTED,
    "error": Category.ERROR,
    "dialogue": Category.MULTI_TURN,
    "noisy": Category.NOISY,
}


def from_training(row: TrainExample) -> Example:
    """Turn one of our validation conversations into a question with an expected next step."""
    start = max(i for i, m in enumerate(row.messages) if m["role"] == "user")
    step = next(
        i
        for i, m in enumerate(row.messages)
        if i > start and m["role"] == "assistant" and i not in row.skip
    )
    target = row.messages[step]
    intents = {"clarify": "clarify", "ask_back": "clarify", "unsupported": "refuse"}
    intent = intents.get(row.category, "answer")
    if row.category == "error" and says_no(target["content"]):
        intent = "refuse"
    expected: dict = {"intent": "tool" if target.get("tool_calls") else intent}
    if target.get("tool_calls"):
        expected["calls"] = [_rules(call) for call in target["tool_calls"]]
    return Example(
        id=row.id,
        category=_CATEGORIES.get(row.category, Category.SINGLE),
        messages=row.messages[:step],
        expected=expected,
        why="from the validation data",
    )


def _rules(call: dict) -> dict:
    name, arguments = call["name"], call["arguments"]
    rules = {}
    if name == "calculate":
        from voiceagent.tools.builtin.calculate import Calculate, CalculateInput

        rules = {"expression": {"result": Calculate().run(CalculateInput(**arguments)).result}}
    elif name == "search_files":
        rules = {"query": {"contains": ["|".join(arguments["query"].split())]}}
    elif name == "create_note":
        words = [w.strip(".,").lower() for w in arguments["text"].split()]
        rules = {"text": {"contains": [w for w in words if len(w) > 4]}}
    return {"name": name, "rules": rules, "sample": arguments}


def convert(rows: list[TrainExample]) -> list[Example]:
    """Only our own tools: there are no stand-ins for the tools of the public data. Sums without
    a result, such as the root of a negative number, are left out: no rule can check the call."""
    examples = []
    for row in rows:
        if row.source == "ours":
            with contextlib.suppress(ToolError):
                examples.append(from_training(row))
    return examples


def examples_of(name: str) -> list[Example]:
    if name in SETS:
        return load_frozen(name)
    rows = [TrainExample.model_validate_json(line) for line in VALID[name].read_text().splitlines()]
    return convert(rows)


def next_step(llm, example: Example, prompt: str) -> Prediction:
    messages = [{"role": "system", "content": prompt}, *example.messages]
    tools = make_registry(example.unseen_tools).schemas()
    text = llm.generate(messages, tools=tools)
    before, tag, _ = text.partition(ToolCallFilter.TAG)
    calls = [Call(**call.model_dump()) for call in parse_tool_calls(text)]
    return Prediction(
        id=example.id,
        condition="",
        calls=calls,
        broken_call=bool(tag) and not calls,
        reply=before.strip(),
    )


async def whole_turn(llm, example: Example, prompt: str) -> Prediction:
    from voiceagent.agent.graph import Agent

    calls: list[Call] = []
    agent = Agent(
        llm,
        make_registry(example.unseen_tools),
        on_tool=lambda call, result: calls.append(Call(**call.model_dump(), ok=result.ok)),
    )

    async def yes(question: str) -> bool:
        return True  # the simulated user agrees, so a needless note really counts as saved

    messages = [{"role": "system", "content": prompt}, *example.messages]
    reply = "".join([piece async for piece in agent.reply(messages, ask=yes)])
    return Prediction(id=example.id, condition="", calls=calls, reply=reply.strip())


def result_file(folder: Path, set_name: str, model: str, condition: str) -> Path:
    return folder / f"{set_name}_{model}_{condition}.jsonl"


def current_commit() -> str:
    command = ["git", "rev-parse", "--short", "HEAD"]
    return subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()


def describe_adapter(folder: Path) -> dict:
    """Which trained weights were used, and how they were made."""
    state = json.loads((folder / "state.json").read_text())
    weights = (folder / "adapters.safetensors").read_bytes()
    return {
        "name": state["config"]["name"],
        "step": state["step"],
        "sha256": hashlib.sha256(weights).hexdigest(),
        "config": state["config"],
    }


def run_info(set_name: str, settings: Settings) -> dict:
    """Everything needed to repeat the run."""
    lock = json.loads((PROJECT_ROOT / "models.lock.json").read_text())
    adapter = settings.llm_adapter
    info = {
        "set": set_name,
        "test_set": SETS[set_name].fingerprint if set_name in SETS else None,
        "model": settings.llm_model,
        "revision": lock[settings.llm_model]["revision"],
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "prompts": {
            n: prompt for n, (prompt, _, tuned) in CONDITIONS.items() if tuned == bool(adapter)
        },
    }
    return info | ({"adapter": describe_adapter(adapter)} if adapter else {})


def write_info(path: Path, info: dict, conditions: list[str]) -> None:
    """Keep the description of earlier runs, and never mix answers made with different settings."""
    saved = json.loads(path.read_text()) if path.exists() else info
    if changed := [key for key in info if saved.get(key) != info[key]]:
        raise SystemExit(
            f"{path.name} describes a run with another {', '.join(changed)}. Use another --out."
        )
    saved["commits"] = saved.get("commits", {}) | dict.fromkeys(conditions, current_commit())
    path.write_text(json.dumps(saved, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set", choices=[*VALID, *SETS], required=True)
    parser.add_argument(
        "--conditions", nargs="+", choices=list(CONDITIONS), default=["A", "B", "D"]
    )
    parser.add_argument("--adapter", type=Path, help="trained weights, for C and E")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    if {CONDITIONS[name][2] for name in args.conditions} != {bool(args.adapter)}:
        parser.error("C and E need --adapter. A, B and D must run without it.")

    enforce_offline()
    examples = examples_of(args.set)
    # Temperature 0: always the most likely word. No prompt cache: the answer to one example must
    # not depend on the one before.
    settings = Settings(
        temperature=0.0, max_tokens=256, prompt_cache=False, llm_adapter=args.adapter
    )
    args.out.mkdir(parents=True, exist_ok=True)

    from voiceagent.core.workers import run_mlx
    from voiceagent.llm.engine import LLMEngine

    async def work() -> None:
        print(f"Loading {settings.llm_model} ...", flush=True)
        llm = await run_mlx(LLMEngine, settings)
        tuned = "_finetuned" if args.adapter else ""
        path = args.out / f"{args.set}_{settings.llm_model}{tuned}_info.json"
        write_info(path, run_info(args.set, settings), args.conditions)
        for condition in args.conditions:
            prompt, agent_loop, _ = CONDITIONS[condition]
            path = result_file(args.out, args.set, settings.llm_model, condition)
            lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
            finished = {json.loads(line)["id"] for line in lines}
            left = [example for example in examples if example.id not in finished]
            started = time.perf_counter()
            with path.open("a", encoding="utf-8") as file:
                for number, example in enumerate(left, start=1):
                    begin = time.perf_counter()
                    if agent_loop:
                        prediction = await whole_turn(llm, example, prompt)
                    else:
                        prediction = await run_mlx(next_step, llm, example, prompt)
                    prediction.condition = condition
                    prediction.seconds = round(time.perf_counter() - begin, 3)
                    file.write(prediction.model_dump_json() + "\n")
                    file.flush()
                    minutes = (time.perf_counter() - started) / number * (len(left) - number) / 60
                    print(
                        f"\r{condition}: {len(finished) + number}/{len(examples)}, "
                        f"about {minutes:.1f} min left   ",
                        end="",
                        flush=True,
                    )
            print(f"\r{condition}: {len(examples)}/{len(examples)} done{' ' * 24}")

    try:
        asyncio.run(work())
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Run the same command again to continue.") from None


if __name__ == "__main__":
    main()

"""Format and checks of the test set for tool use.

    uv run python -m ml.evaluation.test_set           # check the file and print a summary
    uv run python -m ml.evaluation.test_set --show    # print every example for review
    uv run python -m ml.evaluation.test_set --set test2 --new

Both sets are frozen: their fingerprints are in `SETS`, and a test fails if the content changes.

An example is the conversation so far plus what a correct next step looks like. Expected arguments
are rules, not one exact text: "12*7" and "7 * 12" are both right.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from voiceagent.core.settings import PROJECT_ROOT
from voiceagent.tools import default_registry
from voiceagent.tools.base import ToolError
from voiceagent.tools.builtin.calculate import Calculate, CalculateInput
from voiceagent.tools.builtin.create_note import CreateNoteInput
from voiceagent.tools.builtin.search_files import SearchFilesInput
from voiceagent.tools.registry import Status

EVAL_SETS = PROJECT_ROOT / "eval_sets"
TEST_SET = EVAL_SETS / "tool_use.jsonl"
SECOND_SET = EVAL_SETS / "tool_use_2.jsonl"
UNSEEN_TOOLS = EVAL_SETS / "unseen_tools.json"
# Set on 2026-12-17, before any training data was made. A change needs a new version of the set, and
# every model has to be measured again on it.
FROZEN = "3364d757aab1981c57845e59269ce762d50ed24775e681331fa43903be10ea4a"
# Set on 2026-12-19, before the training data v2 was made.
FROZEN_2 = "497b36504967bd72f82bb35b1d5f86b55b84cca22a1528ba455831f6ab083647"
# Sentences we have already tried on the model. They must not be used again.
USED = [
    PROJECT_ROOT / "benchmarks" / name
    for name in (
        "llm_selection_cases.json",
        "latency_conversations.json",
        "latency_tool_conversations.json",
    )
]
INPUTS = {
    "calculate": CalculateInput,
    "create_note": CreateNoteInput,
    "search_files": SearchFilesInput,
}


class Category(StrEnum):
    SINGLE = "single_tool"
    NO_TOOL = "no_tool"
    CLARIFY = "clarify"
    MULTI_TURN = "multi_turn"
    ERROR = "error_recovery"
    NOISY = "noisy_transcript"
    UNSUPPORTED = "unsupported"
    UNSEEN = "unseen_tool"


# How many examples the finished set should have.
TARGET = {
    Category.SINGLE: 65,
    Category.NO_TOOL: 40,
    Category.MULTI_TURN: 40,
    Category.NOISY: 25,
    Category.CLARIFY: 20,
    Category.ERROR: 20,
    Category.UNSUPPORTED: 15,
    Category.UNSEEN: 15,
}
# The second set was written after the results of the first trained model were known, and before the
# data for the next one was made. It has more examples where something is missing.
TARGET_2 = {
    Category.SINGLE: 35,
    Category.NO_TOOL: 20,
    Category.MULTI_TURN: 22,
    Category.NOISY: 13,
    Category.CLARIFY: 40,
    Category.ERROR: 10,
    Category.UNSUPPORTED: 10,
    Category.UNSEEN: 10,
}


class FrozenSet(NamedTuple):
    path: Path
    fingerprint: str
    target: dict[Category, int]


SETS = {
    "test": FrozenSet(TEST_SET, FROZEN, TARGET),
    "test2": FrozenSet(SECOND_SET, FROZEN_2, TARGET_2),
}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArgumentRule(Strict):
    """What an argument must look like. "a|b" means a or b. Case is ignored."""

    result: str | None = None  # for expressions: the value after calculating
    equals: str | int | float | None = None
    contains: list[str] = Field(default_factory=list)
    excludes: list[str] = Field(default_factory=list)

    def accepts(self, value) -> bool:
        if self.result is not None and not _same_result(str(value), self.result):
            return False
        if self.equals is not None and str(value).lower() != str(self.equals).lower():
            return False
        return contains_all(str(value), self.contains) and not contains_any(
            str(value), self.excludes
        )


class ExpectedCall(Strict):
    name: str
    rules: dict[str, ArgumentRule] = Field(default_factory=dict)
    sample: dict = Field(default_factory=dict)  # one correct answer; proves the rules can be met


class Expected(Strict):
    intent: Literal["tool", "answer", "clarify", "refuse"]
    calls: list[ExpectedCall] = Field(default_factory=list)
    reply_contains: list[str] = Field(default_factory=list)
    reply_excludes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _calls_fit_the_intent(self):
        if (self.intent == "tool") != bool(self.calls):
            raise ValueError("calls are required for the intent 'tool' and only then")
        return self


class Example(Strict):
    id: str
    category: Category
    messages: list[dict]  # without the system prompt; ends with a user or tool message
    unseen_tools: list[str] = Field(default_factory=list)  # offered besides our own five
    expected: Expected
    why: str  # what this example tests, for the reviewer
    reviewed: bool = False  # the project owner has read and accepted it

    @property
    def last_user_text(self) -> str:
        return next((m["content"] for m in reversed(self.messages) if m["role"] == "user"), "")


def contains_all(text: str, needed: list[str]) -> bool:
    return all(_has(text, item) for item in needed)


def contains_any(text: str, items: list[str]) -> bool:
    return any(_has(text, item) for item in items)


def _has(text: str, alternatives: str) -> bool:
    """Whole words, so that "no" is not found in "note". An option that starts with a sign, such
    as ".py" or "'t", may also be the end of a word: "resample.py", "couldn't"."""
    text = text.replace("\u2019", "'")
    return any(
        re.search(
            (r"(?<![^\W_])" if option[0].isalnum() else "") + re.escape(option) + r"(?![^\W_])",
            text,
            re.IGNORECASE,
        )
        for option in alternatives.split("|")
    )


def _same_result(expression: str, expected: str) -> bool:
    try:
        output = Calculate().run(CalculateInput(expression=expression))
        return abs(Decimal(output.result) - Decimal(expected)) < Decimal("0.005")
    except (ToolError, ValueError, InvalidOperation):
        return False


def load(path: Path = TEST_SET) -> list[Example]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Example.model_validate_json(line) for line in lines if line.strip()]


def load_frozen(name: str) -> list[Example]:
    if fingerprint(SETS[name].path) != SETS[name].fingerprint:
        raise SystemExit(f"The set {name} has changed since it was frozen.")
    return load(SETS[name].path)


def fingerprint(test_set: Path = TEST_SET, unseen_tools: Path = UNSEEN_TOOLS) -> str:
    """SHA-256 of everything that can influence a score.

    `reviewed` is left out: reading an example later does not change what is measured.
    """
    rows = [json.loads(line) for line in test_set.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("reviewed", None)
    content = [rows, json.loads(unseen_tools.read_text(encoding="utf-8"))]
    text = json.dumps(content, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def used_sentences() -> set[str]:
    found: set[str] = set()

    def collect(node) -> None:
        if isinstance(node, str):
            found.add(normalise(node))
        elif isinstance(node, list):
            for item in node:
                collect(item)

    for path in USED:
        data = json.loads(path.read_text(encoding="utf-8"))
        collect([case["say"] for case in data["cases"]] if isinstance(data, dict) else data)
    return found


def problems(examples: list[Example]) -> list[str]:
    """Everything that is wrong with the set. Empty means it is consistent."""
    found = []
    ours = {schema["function"]["name"] for schema in default_registry().schemas()}
    unseen = {tool["function"]["name"]: tool for tool in json.loads(UNSEEN_TOOLS.read_text())}
    if overlap := ours & set(unseen):
        found.append(f"unseen tools that we already have: {overlap}")
    used = used_sentences()
    ids = Counter(example.id for example in examples)
    found += [f"{name}: id used {count} times" for name, count in ids.items() if count > 1]
    prompts = Counter(json.dumps(example.messages) for example in examples)
    found += [f"same conversation twice: {p[:80]}" for p, count in prompts.items() if count > 1]

    for example in examples:

        def report(text: str, example_id: str = example.id) -> None:
            found.append(f"{example_id}: {text}")

        if example.last_user_text and normalise(example.last_user_text) in used:
            report("this sentence was already tried on the model")
        if (example.category is Category.UNSEEN) != bool(example.unseen_tools):
            report("unseen_tools does not fit the category")
        for text in _message_problems(example.messages):
            report(text)
        offered = ours | set(example.unseen_tools)
        if missing := set(example.unseen_tools) - set(unseen):
            report(f"unknown unseen tools: {missing}")
        for call in example.expected.calls:
            if call.name not in offered:
                report(f"expects a tool that is not offered: {call.name}")
                continue
            try:
                if call.name in INPUTS:
                    INPUTS[call.name].model_validate(call.sample)
                elif call.name in ours and call.sample:
                    report(f"{call.name} takes no arguments")
                elif call.name in unseen:
                    required = unseen[call.name]["function"]["parameters"].get("required", [])
                    if not set(required) <= set(call.sample):
                        report("sample misses a required argument")
            except ValueError as error:
                report(f"sample is not a valid call: {error}")
            if set(call.rules) != set(call.sample):
                report("rules and sample must name the same arguments")
            for name, rule in call.rules.items():
                if name in call.sample and not rule.accepts(call.sample[name]):
                    report(f"sample breaks its own rule for {name}")
    return found


def _message_problems(messages: list[dict]) -> list[str]:
    found = []
    if not messages or messages[0]["role"] != "user":
        found.append("must start with a user message")
    if not messages or messages[-1]["role"] not in ("user", "tool"):
        found.append("must end with a user or tool message")
    open_calls = 0
    for message in messages:
        if message["role"] == "tool":
            open_calls -= 1
            result = json.loads(message["content"])
            if result.get("status") not in set(Status):
                found.append("tool result without a valid status")
        elif open_calls:
            found.append("a tool call has no result")
        if message["role"] == "assistant":
            open_calls = len(message.get("tool_calls", []))
    if open_calls:
        found.append("number of tool calls and results differs")
    return found


def show(example: Example) -> None:
    print(f"\n{example.id}  [{example.category}]  {example.why}")
    for message in example.messages:
        for call in message.get("tool_calls", []):
            print(f"    (calls {call['name']} {json.dumps(call['arguments'])})")
        if message["content"]:
            print(f"    {message['role']}: {message['content']}")
    expected = example.expected
    print(f"  expected: {expected.intent}", end="")
    for call in expected.calls:
        print(f", {call.name} {json.dumps(call.sample)}", end="")
    if expected.reply_contains:
        print(f", reply has {expected.reply_contains}", end="")
    if expected.reply_excludes:
        print(f", reply must not have {expected.reply_excludes}", end="")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--show", action="store_true", help="print every example")
    parser.add_argument("--new", action="store_true", help="print the ones not yet reviewed")
    parser.add_argument("--set", choices=list(SETS), default="test")
    args = parser.parse_args()
    path, frozen, target_numbers = SETS[args.set]
    examples = load(path)
    for example in examples:
        if args.show or (args.new and not example.reviewed):
            show(example)
    counts = Counter(example.category for example in examples)
    print(f"\n{'category':<18} have  target")
    for category, target in target_numbers.items():
        print(f"{category:<18} {counts[category]:>4}  {target:>6}")
    print(f"{'total':<18} {len(examples):>4}  {sum(target_numbers.values()):>6}")
    print(f"{'reviewed':<18} {sum(example.reviewed for example in examples):>4}")
    print(f"{'fingerprint':<18} {fingerprint(path)[:12]}")
    if fingerprint(path) != frozen:
        raise SystemExit("\nThe test set has changed since it was frozen.")
    if found := problems(examples):
        raise SystemExit("\n" + "\n".join(found))
    print("\nNo problems found.")


if __name__ == "__main__":
    main()

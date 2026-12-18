"""Build the training data with one command. The same recipe always gives the same files.

uv run python -m ml.data.build              # build data/processed/v1
uv run python -m ml.data.build --check      # build and compare with the recorded hashes
uv run python -m ml.data.build --recipe v2  # the same for another recipe in configs/data
uv run python -m ml.data.build --sample 100 # print random training examples for review
"""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from ml.data import ask_back, public, synthetic
from ml.data.example import PROMPTS, TrainExample, problems
from ml.data.similarity import closest, embed, without_repeats
from ml.evaluation.test_set import SETS, load_frozen, normalise, used_sentences
from voiceagent.core.settings import PROJECT_ROOT, Settings
from voiceagent.llm.chat_template import use_project_template

RECIPES = PROJECT_ROOT / "configs/data"
RAW = PROJECT_ROOT / "data/raw"
PROCESSED = PROJECT_ROOT / "data/processed"


def no_leaks(
    examples: list[TrainExample], limit: float, sets: list[str]
) -> tuple[list[TrainExample], Counter]:
    """Remove every example with a sentence that is equal or too similar to one in a test set."""
    rows = [example for name in sets for example in load_frozen(name)]
    test = sorted({m["content"] for e in rows for m in e.messages if m["role"] == "user"})
    known = {normalise(text) for text in test} | used_sentences()
    texts = sorted({text for example in examples for text in example.user_texts})
    scores, _ = closest(texts, test)
    too_close = {text for text, score in zip(texts, scores, strict=True) if score >= limit}
    kept, dropped = [], Counter()
    for example in examples:
        if any(normalise(text) in known for text in example.user_texts):
            dropped[f"{example.source}: same sentence"] += 1
        elif any(text in too_close for text in example.user_texts):
            dropped[f"{example.source}: too similar"] += 1
        else:
            kept.append(example)
    return kept, dropped


def choose_public(recipe: dict, report: dict) -> list[TrainExample]:
    chosen = []
    for source, wanted in recipe["public"].items():
        usable, reasons = public.convert(source, public.read(source, RAW))
        report["public"][source] = {"usable": len(usable), "rejected": dict(reasons.most_common())}
        rng = random.Random(f"{recipe['seed']}-{source}")
        for category, number in wanted.items():
            pool = [example for example in usable if example.category == category]
            # Take more than needed, because some are dropped as repeats or leaks.
            pool = rng.sample(pool, min(len(pool), number * 3))
            keep = without_repeats(
                embed([example.user_texts[0] for example in pool]),
                recipe["max_similarity_public"],
            )
            pool, dropped = no_leaks(
                [pool[i] for i in keep], recipe["max_similarity_to_test"], recipe["test_sets"]
            )
            report["leaks_removed"].update(dropped)
            # Examples that a person found to be wrong or unsuitable while reading a sample.
            rejected = recipe["rejected_in_review"]
            chosen += [example for example in pool[:number] if example.id not in rejected]
    return chosen


def split(
    examples: list[TrainExample], share: float, seed: int
) -> tuple[list[TrainExample], list[TrainExample]]:
    """Hold out whole templates. Otherwise validation would only test known sentences with other
    numbers, and it would look good even if the model has learned the templates by heart."""
    by_category: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for example in examples:
        group = example.group.removeprefix("noisy-")
        by_category[f"{example.source}-{example.category}"][group].append(example)
    held_out: set[str] = set()
    for name, groups in sorted(by_category.items()):
        order = sorted(groups)
        random.Random(f"{seed}-split-{name}").shuffle(order)
        total = sum(len(members) for members in groups.values())
        taken = 0
        for group in order:
            size = len(groups[group])
            if taken + size <= round(total * share):
                held_out.add(group)
                taken += size
    train, valid = [], []
    for example in examples:
        (valid if example.group.removeprefix("noisy-") in held_out else train).append(example)
    return train, valid


def with_prompt(example: TrainExample) -> list[dict]:
    return [{"role": "system", "content": PROMPTS[example.prompt]}, *example.messages]


def token_lengths(examples: list[TrainExample]) -> list[int]:
    from transformers import AutoTokenizer

    settings = Settings()
    tokenizer = use_project_template(
        AutoTokenizer.from_pretrained(str(settings.model_path(settings.llm_model)))
    )
    return [
        len(
            tokenizer.encode(
                tokenizer.apply_chat_template(
                    with_prompt(example), tools=example.tools, tokenize=False
                )
            )
        )
        for example in examples
    ]


def write(path: Path, examples: list[TrainExample]) -> str:
    lines = [json.dumps(e.model_dump(), ensure_ascii=False, sort_keys=True) for e in examples]
    data = ("\n".join(lines) + "\n").encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def build(name: str = "v1") -> dict:
    recipe = {"test_sets": ["test"]} | json.loads((RECIPES / f"{name}.json").read_text())
    report: dict = {"public": {}, "leaks_removed": Counter()}

    ours = synthetic.generate(recipe["seed"])
    if recipe.get("ask_back"):
        ours += synthetic.generate(recipe["seed"], plan=ask_back.PLAN)
    ours, dropped = no_leaks(ours, recipe["max_similarity_to_test"], recipe["test_sets"])
    report["leaks_removed"].update(dropped)
    examples = ours + choose_public(recipe, report)

    if bad := [(e.id, found) for e in examples if (found := problems(e))]:
        raise SystemExit(f"{len(bad)} examples are not valid, for example {bad[0]}")
    lengths = token_lengths(examples)
    too_long = sum(length > recipe["max_tokens"] for length in lengths)
    examples = [
        e for e, length in zip(examples, lengths, strict=True) if length <= recipe["max_tokens"]
    ]

    train, valid = split(examples, recipe["valid_share"], recipe["seed"])
    rng = random.Random(f"{recipe['seed']}-order")
    rng.shuffle(train)
    rng.shuffle(valid)
    # A very small set that the model should be able to learn by heart, to test the training code.
    smoke = train[: recipe["smoke"]]

    folder = PROCESSED / recipe["name"]
    folder.mkdir(parents=True, exist_ok=True)
    files = {"train": train, "valid": valid, "smoke": smoke}
    lengths.sort()
    report |= {
        "recipe": recipe,
        "test_sets": {name: SETS[name].fingerprint for name in recipe["test_sets"]},
        "files": {
            name: {"examples": len(part), "sha256": write(folder / f"{name}.jsonl", part)}
            for name, part in files.items()
        },
        "categories": {
            name: dict(sorted(Counter(f"{e.source}/{e.category}" for e in part).items()))
            for name, part in files.items()
        },
        "tokens": {
            "median": lengths[len(lengths) // 2],
            "p95": lengths[int(len(lengths) * 0.95)],
            "max": lengths[-1],
            "removed_as_too_long": too_long,
        },
        "leaks_removed": dict(sorted(report["leaks_removed"].items())),
    }
    return report


def show(name: str, number: int, seed: int) -> None:
    path = PROCESSED / name / "train.jsonl"
    rows = [TrainExample.model_validate_json(line) for line in path.read_text().splitlines()]
    for count, example in enumerate(random.Random(seed).sample(rows, number), start=1):
        print(f"\n[{count}] {example.id}  ({example.category})")
        if example.source != "ours":
            print("    tools:", ", ".join(tool["function"]["name"] for tool in example.tools))
        for index, message in enumerate(example.messages):
            note = "   <- not learned" if index in example.skip else ""
            for call in message.get("tool_calls", []):
                print(f"    calls {call['name']} {json.dumps(call['arguments'])}{note}")
            if message["content"]:
                print(f"    {message['role']}: {message['content'][:300]}{note}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare with the recorded hashes")
    parser.add_argument("--sample", type=int, metavar="N", help="print N random examples")
    parser.add_argument("--recipe", default="v1", help="a file in configs/data")
    args = parser.parse_args()
    if args.sample:
        show(args.recipe, args.sample, seed=100)
        return
    report = build(args.recipe)
    manifest = RECIPES / f"{args.recipe}.manifest.json"
    print(json.dumps({key: report[key] for key in report if key != "recipe"}, indent=2))
    if args.check:
        if json.loads(manifest.read_text())["files"] != report["files"]:
            raise SystemExit("The files differ from the recorded ones.")
        print("The files are identical to the recorded ones.")
    else:
        manifest.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Did the fine-tuning damage abilities that it was not meant to change?

    uv run --no-sync python -m ml.evaluation.retention run
    uv run --no-sync python -m ml.evaluation.retention run --adapter models/adapters/v2/best
    uv run --no-sync python -m ml.evaluation.retention report

Two public question sets, both with an MIT licence, read from data/raw (never committed):

- MMLU (Hendrycks et al. 2021): knowledge from 57 subjects, four choices. The model does not write
  an answer. We compare how likely it finds the letters A, B, C and D as the next word.
- GSM8K (Cobbe et al. 2021): word problems in maths. The model writes out its reasoning, so this
  also shows whether training on short spoken replies hurt longer answers.

The questions, the prompts and the limits below were fixed before any model was run on them. Our
prompts differ from the official ones, so the scores must not be compared with published ones. Only
the difference between our two models counts.
"""

import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.evaluation.run import RESULTS, describe_adapter, write_info
from ml.evaluation.stats import confidence_interval, mcnemar
from voiceagent.core.settings import PROJECT_ROOT, Settings, enforce_offline

RAW = PROJECT_ROOT / "data/raw"
FILES = {  # revision on Hugging Face and SHA-256 of the file
    "mmlu": (
        "c30699e8356da336a370243923dbaf21066bb9fe",
        "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    ),
    "gsm8k": (
        "740312add88f781978c0658806c59bc2815b9866",
        "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    ),
}
SEED = 7
PER_SUBJECT = 20  # 57 subjects, 1140 questions
MATHS = 200
# Kept, if we can be 95% sure that the trained model lost less than this many points.
LIMIT = {"mmlu": 3.0, "gsm8k": 10.0}  # GSM8K has fewer questions, so it only shows large losses
LETTERS = "ABCD"
SYSTEM = "You are a helpful assistant."
MAX_TOKENS = 512


def read(name: str) -> list[dict]:
    import pyarrow.parquet as parquet

    path = RAW / name / "test.parquet"
    if not path.exists():
        raise SystemExit(f"{path} is missing. The download command is in docs/EVALUATION.md.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name][1]:
        raise SystemExit(f"{path} is damaged or another version. Please download it again.")
    return parquet.read_table(path).to_pylist()


def choose_mmlu(rows: list[dict], per_subject: int = PER_SUBJECT) -> list[dict]:
    subjects = defaultdict(list)
    for number, row in enumerate(rows):
        choices = "\n".join(f"{x}. {c}" for x, c in zip(LETTERS, row["choices"], strict=True))
        text = f"{row['question'].strip()}\n\n{choices}\n\nAnswer with the letter only."
        item = {"id": f"mmlu-{number}", "text": text, "right": LETTERS[row["answer"]]}
        subjects[row["subject"]].append(item | {"subject": row["subject"]})
    return [
        item
        for name in sorted(subjects)
        for item in random.Random(f"{SEED}-{name}").sample(subjects[name], per_subject)
    ]


def choose_gsm8k(rows: list[dict], number: int = MATHS) -> list[dict]:
    end = "\n\nThink step by step. Then write the result on the last line as: Answer: <number>"
    items = [
        {"id": f"gsm8k-{n}", "text": row["question"].strip() + end, "right": result_of(row)}
        for n, row in enumerate(rows)
    ]
    return random.Random(f"{SEED}-gsm8k").sample(items, number)


def result_of(row: dict) -> str:
    return row["answer"].rsplit("####", 1)[1].strip().replace(",", "")


def final_number(text: str) -> float | None:
    """The number after the last "Answer:". Without one, the last number in the text."""
    _, found, end = text.rpartition("Answer:")
    numbers = re.findall(r"-?\d+(?:\.\d+)?", (end if found else text).replace(",", ""))
    if not numbers:
        return None
    return float(numbers[0] if found else numbers[-1])


def difference(first: list[bool], second: list[bool], rounds: int = 10_000) -> tuple:
    """Change from the first to the second in points, with a 95% interval. Both answered the same
    questions, so whole pairs are drawn."""
    change = 100 * (np.array(second, dtype=float) - np.array(first, dtype=float))
    picks = np.random.default_rng(0).integers(0, len(change), size=(rounds, len(change)))
    low, high = np.percentile(change[picks].mean(axis=1), [2.5, 97.5])
    return float(change.mean()), float(low), float(high)


def verdict(low: float, high: float, limit: float) -> str:
    if high < 0:
        return "a real loss" if low < -limit else "a real but small loss"
    return "kept" if low > -limit else "not clear"


# --- Running the models --------------------------------------------------------------------------


def messages(item: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["text"]}]


def pick_letter(llm, item: dict) -> dict:
    import mlx.core as mx

    prompt = llm.tokenizer.apply_chat_template(
        messages(item), add_generation_prompt=True, return_dict=False
    )
    tokens = [llm.tokenizer.encode(x, add_special_tokens=False) for x in LETTERS]
    assert all(len(token) == 1 for token in tokens)
    scores = llm.model(mx.array([prompt]))[0, -1][mx.array([token[0] for token in tokens])]
    picked = LETTERS[int(mx.argmax(scores).item())]
    return {"picked": picked, "correct": picked == item["right"]}


def solve(llm, item: dict) -> dict:
    reply = llm.generate(messages(item))
    found = final_number(reply)
    return {"reply": reply, "correct": found is not None and found == float(item["right"])}


def result_file(folder: Path, name: str, tuned: bool) -> Path:
    return folder / f"retention_{name}_{'finetuned' if tuned else 'original'}.jsonl"


def run(adapter: Path | None, folder: Path) -> None:
    work = {  # both are read first, so that a missing file is noticed at once
        "mmlu": (choose_mmlu(read("mmlu")), pick_letter),
        "gsm8k": (choose_gsm8k(read("gsm8k")), solve),
    }
    enforce_offline()
    from voiceagent.llm.engine import LLMEngine

    settings = Settings(
        temperature=0.0, max_tokens=MAX_TOKENS, prompt_cache=False, llm_adapter=adapter
    )
    lock = json.loads((PROJECT_ROOT / "models.lock.json").read_text())
    info = {
        "model": settings.llm_model,
        "revision": lock[settings.llm_model]["revision"],
        "data": {name: list(values) for name, values in FILES.items()},
        "seed": SEED,
        "max_tokens": MAX_TOKENS,
        "adapter": describe_adapter(adapter) if adapter else None,
    }
    kind = "finetuned" if adapter else "original"
    folder.mkdir(parents=True, exist_ok=True)
    write_info(folder / f"retention_{kind}_info.json", info, list(work))
    print(f"Loading {settings.llm_model} ({kind}) ...", flush=True)
    llm = LLMEngine(settings)
    for name, (items, answer) in work.items():
        path = result_file(folder, name, bool(adapter))
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        finished = {json.loads(line)["id"] for line in lines}
        left = [item for item in items if item["id"] not in finished]
        started = time.perf_counter()
        with path.open("a", encoding="utf-8") as file:
            for number, item in enumerate(left, start=1):
                row = {"id": item["id"]} | answer(llm, item)
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                minutes = (time.perf_counter() - started) / number * (len(left) - number) / 60
                done = f"{len(finished) + number}/{len(items)}"
                print(f"\r{name}: {done}, about {minutes:.1f} min left   ", end="", flush=True)
        print(f"\r{name}: {len(items)}/{len(items)} done{' ' * 24}")


def report(folder: Path) -> None:
    results = {}
    for name, items in (
        ("mmlu", choose_mmlu(read("mmlu"))),
        ("gsm8k", choose_gsm8k(read("gsm8k"))),
    ):
        answers = []
        for tuned in (False, True):
            path = result_file(folder, name, tuned)
            rows = map(json.loads, path.read_text().splitlines()) if path.exists() else []
            saved = {row["id"]: row["correct"] for row in rows}
            if missing := sum(item["id"] not in saved for item in items):
                raise SystemExit(f"{path.name}: {missing} answers are missing.")
            answers.append([saved[item["id"]] for item in items])
        change, low, high = difference(*answers)
        only_original, only_tuned, p = mcnemar(*answers)
        results[name] = {
            "questions": len(items),
            "original": sum(answers[0]) / len(items),
            "original_interval": confidence_interval(answers[0]),
            "finetuned": sum(answers[1]) / len(items),
            "finetuned_interval": confidence_interval(answers[1]),
            "change_in_points": change,
            "change_interval": [low, high],
            "only_original_right": only_original,
            "only_finetuned_right": only_tuned,
            "p": p,
            "limit": LIMIT[name],
            "verdict": verdict(low, high, LIMIT[name]),
        }
        r = results[name]
        print(f"\n{name}, {len(items)} questions")
        print(f"  original {100 * r['original']:.1f}%, fine-tuned {100 * r['finetuned']:.1f}%")
        print(f"  change {change:+.1f} points, 95% interval {low:+.1f} to {high:+.1f}")
        print(f"  only original right {only_original}, only fine-tuned {only_tuned}, p = {p:.4f}")
        print(f"  with a limit of {LIMIT[name]:.0f} points: {r['verdict']}")
    (folder / "retention_report.json").write_text(json.dumps(results, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["run", "report"])
    parser.add_argument("--adapter", type=Path, help="trained weights; without it: original model")
    parser.add_argument("--out", type=Path, default=RESULTS / "v2")
    args = parser.parse_args()
    if args.what == "report":
        report(args.out)
        return
    try:
        run(args.adapter, args.out)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Run the same command again to continue.") from None


if __name__ == "__main__":
    main()

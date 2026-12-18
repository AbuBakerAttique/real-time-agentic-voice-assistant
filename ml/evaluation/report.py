"""Score saved answers and print the tables.

uv run --no-sync python -m ml.evaluation.report --set valid
uv run --no-sync python -m ml.evaluation.report --set test --wrong B   # every mistake of B
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from ml.evaluation.run import CONDITIONS, RESULTS, VALID, examples_of, result_file
from ml.evaluation.scoring import RIGHT_WITHOUT_TOOL, Prediction, Score, score, valid_call
from ml.evaluation.stats import confidence_interval, mcnemar
from ml.evaluation.test_set import SETS, Example
from voiceagent.core.settings import Settings


def share(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def details(examples: list[Example], predictions: list[Prediction]) -> dict[str, float | None]:
    """Rates that show where the mistakes come from."""
    pairs = list(zip(examples, predictions, strict=True))
    needs_tool = [(e, p) for e, p in pairs if e.expected.calls]
    no_tool = [(e, p) for e, p in pairs if not e.expected.calls]
    calls = [(e, call) for e, p in pairs for call in p.calls]
    offered = {"calculate", "create_note", "get_datetime", "git_status", "search_files"}
    return {
        "tool used when needed": share([bool(p.calls) for _, p in needs_tool]),
        "right tool when one was used": share(
            [p.calls[0].name == e.expected.calls[0].name for e, p in needs_tool if p.calls]
        ),
        "needless tool call": share([bool(p.calls) for _, p in no_tool]),
        "calls with valid arguments": share([valid_call(call, e) for e, call in calls]),
        "calls to a tool that does not exist": share(
            [call.name not in offered | set(e.unseen_tools) for e, call in calls]
        ),
        "unreadable calls": share([p.broken_call for _, p in pairs]),
    }


def load_scores(
    set_name: str, model: str, condition: str, folder: Path
) -> tuple[list[Example], list[Prediction], list[Score]] | None:
    """None if this condition has not been run completely."""
    path = result_file(folder, set_name, model, condition)
    if not path.exists():
        return None
    examples = examples_of(set_name)
    lines = path.read_text(encoding="utf-8").splitlines()
    saved = {p.id: p for p in map(Prediction.model_validate_json, lines)}
    if missing := [e.id for e in examples if e.id not in saved]:
        print(f"{condition}: {len(missing)} examples are missing, so it is left out.")
        return None
    predictions = [saved[e.id] for e in examples]
    loop = CONDITIONS[condition][1]
    scores = [score(e, p, loop) for e, p in zip(examples, predictions, strict=True)]
    return examples, predictions, scores


def build(set_name: str, model: str, folder: Path) -> dict:
    report: dict = {"set": set_name, "model": model, "conditions": {}, "comparisons": {}}
    right: dict[str, list[bool]] = {}
    for condition in CONDITIONS:
        if not (loaded := load_scores(set_name, model, condition, folder)):
            continue
        examples, predictions, scores = loaded
        correct = [s.correct for s in scores]
        right[condition] = correct
        categories = sorted({s.category for s in scores})
        report["conditions"][condition] = {
            "examples": len(scores),
            "correct": share(correct),
            "interval": confidence_interval(correct),
            "correct_or_right_without_tool": share(
                [s.correct or s.reason == RIGHT_WITHOUT_TOOL for s in scores]
            ),
            "categories": {
                c: share([s.correct for s in scores if s.category == c]) for c in categories
            },
            "details": details(examples, predictions),
            "reasons": dict(Counter(s.reason for s in scores if s.reason).most_common()),
            "seconds_per_example": round(sum(p.seconds for p in predictions) / len(predictions), 2),
        }
    names = list(right)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            only_first, only_second, p = mcnemar(right[first], right[second])
            report["comparisons"][f"{first} vs {second}"] = {
                f"only {first} right": only_first,
                f"only {second} right": only_second,
                "p": p,
            }
    return report


def show(report: dict) -> None:
    results = report["conditions"]
    print(f"\n{report['set']} set, {report['model']}\n")
    print(f"{'':<38}" + "".join(f"{name:>9}" for name in results))

    def row(title: str, values: list[str]) -> None:
        print(f"{title:<38}" + "".join(f"{value:>9}" for value in values))

    row("correct", [percent(r["correct"]) for r in results.values()])
    row("  95% interval, from", [percent(r["interval"][0]) for r in results.values()])
    row("  95% interval, to", [percent(r["interval"][1]) for r in results.values()])
    row(
        "also counting sums without the tool",
        [percent(r["correct_or_right_without_tool"]) for r in results.values()],
    )
    for part in ("categories", "details"):
        print()
        for name in next(iter(results.values()))[part]:
            row(name, [percent(r[part].get(name)) for r in results.values()])
    print()
    row("seconds per example", [f"{r['seconds_per_example']:.2f}" for r in results.values()])
    for name, r in results.items():
        print(f"\nMistakes of {name}:", ", ".join(f"{n}x {why}" for why, n in r["reasons"].items()))
    for name, result in report["comparisons"].items():
        counts = ", ".join(f"{key}: {value}" for key, value in result.items() if key != "p")
        print(f"{name}: {counts}, p = {result['p']:.4f}")


def show_answers(loaded: tuple, only_wrong: bool) -> None:
    for example, prediction, result in zip(*loaded, strict=True):
        if only_wrong and result.correct:
            continue
        print(f"\n{example.id}  {result.reason or 'correct'}  (expected {result.expected})")
        print(f"    user: {example.last_user_text}")
        for call in prediction.calls:
            print(f"    calls {call.name} {json.dumps(call.arguments, ensure_ascii=False)}")
        if prediction.reply:
            print(f"    reply: {prediction.reply[:300]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set", choices=[*VALID, *SETS], required=True)
    parser.add_argument("--wrong", choices=list(CONDITIONS), help="print the mistakes")
    parser.add_argument("--answers", choices=list(CONDITIONS), help="print every answer")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    model = Settings().llm_model
    if condition := args.wrong or args.answers:
        if loaded := load_scores(args.set, model, condition, args.out):
            show_answers(loaded, only_wrong=bool(args.wrong))
        return
    report = build(args.set, model, args.out)
    if not report["conditions"]:
        raise SystemExit("There are no complete results yet.")
    show(report)
    (args.out / f"{args.set}_{model}_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

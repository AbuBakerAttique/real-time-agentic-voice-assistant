"""The measured results for the Results view, read from the files the tests and benchmarks wrote.

Nothing is typed in here: a chart whose files are missing is left out. The numbers and their
limits are explained in docs/EVALUATION.md and benchmarks/REPORT.md.
"""

import json
import logging
from collections.abc import Callable
from pathlib import Path

from voiceagent.core.settings import PROJECT_ROOT

log = logging.getLogger(__name__)

TESTS = "ml/evaluation/results"
SPEED = "benchmarks/results"
MODEL = "qwen3-4b-instruct-4bit"
NAMES = {"original": "Original model", "v1": "Fine-tuned v1", "v2": "Fine-tuned v2"}

# Reads one result file, named from the project folder.
Read = Callable[[str], dict]


def load_results(root: Path = PROJECT_ROOT) -> dict:
    def collect(makers: list) -> list[dict]:
        found = []
        for make in makers:
            files: list[str] = []

            def read(name: str, files=files) -> dict:
                files.append(name)
                return json.loads((root / name).read_text(encoding="utf-8"))

            try:
                found.append(make(read) | {"files": files})
            except FileNotFoundError as error:
                log.info("No result file %s", error.filename)
            except (ValueError, KeyError, TypeError):
                log.exception("A result file could not be read: %s", files[-1])
        return found

    return {
        "names": NAMES,
        "figures": collect([best_tool_use, stop_time, word_errors]),
        "charts": collect([tool_use, response_time, needless_tools, general_ability]),
    }


def percent(share: float) -> float:
    return round(100 * share, 1)


def best_tool_use(read: Read) -> dict:
    scores = read(f"{TESTS}/v2/test2_{MODEL}_report.json")["conditions"]
    return {
        "label": "Uses its tools correctly, fine-tuned",
        "value": f"{percent(scores['E']['correct'])}%",
        "note": f"{scores['E']['examples']} new questions; "
        f"original model: {percent(scores['D']['correct'])}%",
    }


def stop_time(read: Read) -> dict:
    summary = read(f"{SPEED}/stop_time_live_160ms.json")["summary"]
    times = summary["stop_ms"]
    return {
        "label": "Stops when you interrupt",
        "value": f"{times['p50']:.0f} ms",
        "note": f"median of {times['n']} interruptions; 95% within {times['p95']:.0f} ms",
    }


def word_errors(read: Read) -> dict:
    clean = read(f"{SPEED}/stt_comparison.json")["wer_percent"]["clean"]
    return {
        "label": "Words misheard",
        "value": f"{clean['parakeet']['wer']:.1f}%",
        "note": f"clear read English, {clean['parakeet']['words']:,} words; "
        f"Whisper Small: {clean['whisper']['wer']:.1f}%",
    }


def tool_use(read: Read) -> dict:
    groups = []
    for title, test_set, folders in (
        ("First test set", "test", {"original": "", "v1": "", "v2": "v2/"}),
        ("Second test set", "test2", {"original": "v2/", "v1": "v1/", "v2": "v2/"}),
    ):
        bars = []
        for model, folder in folders.items():
            report = read(f"{TESTS}/{folder}{test_set}_{MODEL}_report.json")
            # D and E are the whole assistant with the original and the fine-tuned model.
            score = report["conditions"]["D" if model == "original" else "E"]
            low, high = map(percent, score["interval"])
            note = f"{score['examples']} questions, 95% interval {low:.0f}–{high:.0f}%"
            bars.append({"model": model, "value": percent(score["correct"]), "note": note})
        groups.append({"name": title, "bars": bars})
    return {
        "title": "Uses its tools correctly",
        "about": "Share of test questions with the right tool calls, answers and refusals. "
        "Version 2 was made after version 1 had been checked on the first set, so the second set "
        "is the fair comparison. Higher is better.",
        "unit": "%",
        "max": 100,
        "groups": groups,
    }


def response_time(read: Read) -> dict:
    groups = []
    for kind, title in (("chat", "Ordinary question"), ("tools", "Question with a tool")):
        times = {
            model: read(f"{SPEED}/end_to_end_phase10_{model}_{kind}.json")["summary"][
                "end_to_end_ms"
            ]
            for model in ("original", "v2")
        }
        for key, name in (("p50", "median"), ("p95", "slow case")):
            groups.append(
                {
                    "name": f"{title}, {name}",
                    "bars": [
                        {
                            "model": model,
                            "value": round(t[key] / 1000, 2),
                            "note": f"{t['n']} questions",
                        }
                        for model, t in times.items()
                    ],
                }
            )
    return {
        "title": "Starts to answer",
        "about": "Seconds from the end of your question to the first sound of the answer, with "
        "0.7 s of them waiting to be sure that you have finished. Slow case: 95% are faster. "
        "Lower is better.",
        "unit": " s",
        "max": None,
        "groups": groups,
    }


def needless_tools(read: Read) -> dict:
    bars = []
    for model in ("original", "v2"):
        summary = read(f"{TESTS}/everyday/{model}.json")["summary"]
        used, turns = summary["turns_with_a_tool"], summary["turns"]
        bars.append(
            {"model": model, "value": percent(used / turns), "note": f"{used} of {turns} replies"}
        )
    return {
        "title": "Uses a tool when nobody asked",
        "about": "Share of replies in everyday chats that need no tool. Lower is better. "
        "This is why the original model is still the default.",
        "unit": "%",
        "max": 100,
        "groups": [{"name": "Everyday chat", "bars": bars}],
    }


def general_ability(read: Read) -> dict:
    report = read(f"{TESTS}/v2/retention_report.json")
    return {
        "title": "General ability",
        "about": "Public tests that have nothing to do with tools, to see what the "
        "fine-tuning cost. Higher is better.",
        "unit": "%",
        "max": 100,
        "groups": [
            {
                "name": name,
                "bars": [
                    {
                        "model": model,
                        "value": percent(report[test][key]),
                        "note": f"{report[test]['questions']} questions",
                    }
                    for model, key in (("original", "original"), ("v2", "finetuned"))
                ],
            }
            for test, name in (("mmlu", "General knowledge (MMLU)"), ("gsm8k", "Maths (GSM8K)"))
        ],
    }

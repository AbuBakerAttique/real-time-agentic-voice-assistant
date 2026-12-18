"""Compare versions of the system prompt on training examples, never on the test set.

uv run --no-sync python -m ml.evaluation.tune_prompt
"""

import argparse
import json
import random
import re
from collections import Counter

from ml.data.example import TrainExample
from ml.evaluation.prompt_versions import VERSIONS
from ml.evaluation.run import RESULTS, VALID, convert, next_step
from ml.evaluation.scoring import score
from voiceagent.core.settings import Settings, enforce_offline

TRAIN = VALID.with_name("train.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--number", type=int, default=150)
    parser.add_argument("--versions", nargs="+", choices=list(VERSIONS), default=list(VERSIONS))
    args = parser.parse_args()

    enforce_offline()
    from voiceagent.llm.engine import LLMEngine

    rows = [TrainExample.model_validate_json(line) for line in TRAIN.read_text().splitlines()]
    examples = random.Random(1).sample(convert(rows), args.number)
    # The cache makes this much faster: all examples of a version begin with the same prompt.
    llm = LLMEngine(Settings(temperature=0.0, max_tokens=256, prompt_cache=True))
    RESULTS.mkdir(exist_ok=True)
    table = {}
    for name in args.versions:
        pairs = [(example, next_step(llm, example, VERSIONS[name])) for example in examples]
        scores = [score(example, prediction, agent_loop=False) for example, prediction in pairs]
        replies = [prediction.reply for _, prediction in pairs if not prediction.calls]
        by_category = Counter(s.category for s in scores if s.correct)
        total = Counter(s.category for s in scores)
        table[name] = {
            "correct": sum(s.correct for s in scores) / len(scores),
            "reasons": dict(Counter(s.reason for s in scores if s.reason).most_common()),
            "categories": {c: f"{by_category[c]}/{total[c]}" for c in sorted(total)},
            "words_per_reply": round(sum(len(r.split()) for r in replies) / max(1, len(replies))),
            "not_speakable": sum(bool(re.search(r"\*\*|`|\$|\n", reply)) for reply in replies),
            "wrong": [
                {"user": e.last_user_text, "reply": p.reply[:160], "why": s.reason}
                | {"calls": [call.model_dump(exclude={"ok"}) for call in p.calls]}
                for (e, p), s in zip(pairs, scores, strict=True)
                if s.reason
            ],
        }
        shown = {key: value for key, value in table[name].items() if key != "wrong"}
        print(name, json.dumps(shown), flush=True)
    path = RESULTS / "prompt_versions.json"
    path.write_text(json.dumps({"examples": args.number, "versions": table}, indent=2) + "\n")


if __name__ == "__main__":
    main()

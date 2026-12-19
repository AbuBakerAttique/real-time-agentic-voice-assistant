"""Compare the original model, v1 and v2 on both test sets.

uv run --no-sync python -m ml.evaluation.compare
"""

from ml.evaluation.report import load_scores
from ml.evaluation.run import RESULTS
from ml.evaluation.stats import confidence_interval, mcnemar

R = RESULTS
M = "qwen3-4b-instruct-4bit"
# set -> name in the table -> (folder in results, condition)
where = {
    "test2": {
        "original A": ("v2", "A"),
        "original D": ("v2", "D"),
        "v1 C": ("v1", "C"),
        "v1 E": ("v1", "E"),
        "v2 C": ("v2", "C"),
        "v2 E": ("v2", "E"),
    },
    "test": {
        "original A": (".", "A"),
        "original D": (".", "D"),
        "v1 C": (".", "C"),
        "v1 E": (".", "E"),
        "v2 C": ("v2", "C"),
        "v2 E": ("v2", "E"),
    },
}
pairs = [
    ("original D", "v2 E"),
    ("original A", "v2 C"),
    ("v1 E", "v2 E"),
    ("v1 C", "v2 C"),
    ("original D", "v1 E"),
    ("original A", "v1 C"),
    ("original A", "v2 E"),
]
for name, parts in where.items():
    S = {k: load_scores(name, M, c, R / f)[2] for k, (f, c) in parts.items()}
    ok = {k: [x.correct for x in s] for k, s in S.items()}
    print(f"\n=== {name}")
    print(f"{'':20}" + "".join(f"{k:>12}" for k in S))
    print(f"{'correct':20}" + "".join(f"{100 * sum(v) / len(v):11.1f}%" for v in ok.values()))
    ranges = [
        "{:.0f}-{:.0f}".format(*(100 * x for x in confidence_interval(v))) for v in ok.values()
    ]
    print(f"{'95% interval':20}" + "".join(f"{r:>12}" for r in ranges))
    for c in sorted({x.category for x in S["v2 E"]}):
        shares = [[x.correct for x in s if x.category == c] for s in S.values()]
        print(f"{c:20}" + "".join(f"{100 * sum(v) / len(v):11.1f}%" for v in shares))
    for a, b in pairs:
        first, second, p = mcnemar(ok[a], ok[b])
        print(f"{a} vs {b}: only first right {first}, only second right {second}, p = {p:.4f}")

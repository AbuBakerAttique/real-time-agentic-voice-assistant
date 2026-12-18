"""How sure can we be about a score?"""

from math import comb

import numpy as np


def confidence_interval(correct: list[bool], seed: int = 0, rounds: int = 10_000) -> tuple:
    """95% bootstrap interval of the share that is correct.

    Draw as many examples as we have, with repeats, and note the score. After many rounds, the
    middle 95% of these scores shows how much the result depends on which examples we picked.
    """
    values = np.array(correct, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(values), size=(rounds, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def mcnemar(first: list[bool], second: list[bool]) -> tuple[int, int, float]:
    """Compare two systems on the same examples: (only first right, only second right, p).

    Examples where both are right or both wrong say nothing about the difference. If the systems
    were equally good, the others would split like coin flips. p is the chance of a split at
    least this uneven.
    """
    only_first = sum(a and not b for a, b in zip(first, second, strict=True))
    only_second = sum(b and not a for a, b in zip(first, second, strict=True))
    n = only_first + only_second
    if n == 0:
        return 0, 0, 1.0
    tail = sum(comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2**n
    return only_first, only_second, min(1.0, 2 * tail)

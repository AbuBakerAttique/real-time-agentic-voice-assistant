"""Word error rate (WER).

WER = (substitutions + deletions + insertions) / words in the reference.

Both texts are normalised first with the normaliser from the Whisper paper (lower case,
no punctuation, "fifteen" = "15", contractions expanded, "uh" and "um" removed), so that
only real recognition errors count. Its British/American spelling list is not installed,
so "colour" vs "color" counts as an error, equally for every model.

The rate of a whole set is total errors / total words, not the mean of the per-sentence
rates, which would give a 3-word sentence the same weight as a 40-word one.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np


@dataclass(frozen=True)
class Errors:
    substitutions: int
    deletions: int
    insertions: int
    words: int

    @property
    def total(self) -> int:
        return self.substitutions + self.deletions + self.insertions


@cache
def _normaliser():
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    return EnglishTextNormalizer({})


def normalise(text: str) -> list[str]:
    return _normaliser()(text).split()


def count_errors(reference: list[str], hypothesis: list[str]) -> Errors:
    """Fewest word edits that turn the reference into the hypothesis (Levenshtein)."""
    # Each cell holds (total, substitutions, deletions, insertions).
    row = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, ref in enumerate(reference, start=1):
        previous, row = row, [(i, 0, i, 0)]
        for j, hyp in enumerate(hypothesis, start=1):
            t, s, d, n = previous[j - 1]
            match = (t, s, d, n) if ref == hyp else (t + 1, s + 1, d, n)
            t, s, d, n = previous[j]
            delete = (t + 1, s, d + 1, n)
            t, s, d, n = row[j - 1]
            insert = (t + 1, s, d, n + 1)
            row.append(min(match, delete, insert, key=lambda cell: cell[0]))
    _, s, d, n = row[-1]
    return Errors(s, d, n, len(reference))


def wer(errors: list[Errors]) -> float:
    """In percent."""
    return 100 * sum(e.total for e in errors) / sum(e.words for e in errors)


def bootstrap_interval(
    speakers: list[str], errors: list[Errors], minus: list[Errors] | None = None, rounds=2000
) -> tuple[float, float]:
    """95% interval of the WER, or of the WER difference to `minus` on the same audio.

    Whole speakers are resampled, not sentences: one person's sentences resemble each
    other, and treating them as independent would make the interval too narrow.
    """
    names = sorted(set(speakers))
    index = {name: i for i, name in enumerate(names)}

    def per_speaker(items: list[Errors]) -> np.ndarray:
        sums = np.zeros((len(names), 2))
        for speaker, e in zip(speakers, items, strict=True):
            sums[index[speaker]] += (e.total, e.words)
        return sums

    picks = np.random.default_rng(0).integers(len(names), size=(rounds, len(names)))

    def rates(items: list[Errors]) -> np.ndarray:
        sums = per_speaker(items)[picks].sum(axis=1)
        return 100 * sums[:, 0] / sums[:, 1]

    values = rates(errors) if minus is None else rates(errors) - rates(minus)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)

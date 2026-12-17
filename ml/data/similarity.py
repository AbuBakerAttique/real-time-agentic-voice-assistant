"""Find sentences that mean nearly the same, with the local embedding model.

An embedding is a list of numbers for a sentence. Sentences with a similar meaning get vectors that
point in a similar direction, so their product (cosine similarity) is close to 1.
"""

from collections.abc import Sequence

import numpy as np

from voiceagent.core.settings import Settings, enforce_offline


def embed(texts: Sequence[str]) -> np.ndarray:
    enforce_offline()
    from fastembed import TextEmbedding

    settings = Settings()
    model = TextEmbedding(
        settings.embedding_model, cache_dir=str(settings.models_dir / "embeddings")
    )
    return np.array(list(model.embed(list(texts))))


def closest(texts: Sequence[str], others: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """For every text, the highest similarity to the others and the position of that one."""
    similarity = embed(texts) @ embed(others).T
    return similarity.max(axis=1), similarity.argmax(axis=1)


def without_repeats(vectors: np.ndarray, limit: float) -> list[int]:
    """Positions to keep so that no two of them are more similar than the limit."""
    kept: list[int] = []
    for index, vector in enumerate(vectors):
        if not kept or (vectors[kept] @ vector).max() < limit:
            kept.append(index)
    return kept

"""Text embeddings: turn text into vectors that capture meaning."""

import numpy as np

from voiceagent.core.settings import Settings

# From the model card of bge-small-en-v1.5: for questions only, not for the texts to be found.
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, settings: Settings | None = None):
        from fastembed import TextEmbedding

        settings = settings or Settings()
        self.model = TextEmbedding(
            settings.embedding_model,
            cache_dir=str(settings.models_dir / "embeddings"),
            local_files_only=True,
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        """One unit-length vector per text, so a dot product is the cosine similarity."""
        vectors = np.array(list(self.model.embed(texts)))
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_question(self, question: str) -> np.ndarray:
        return self.embed([QUESTION_PREFIX + question])[0]

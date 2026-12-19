"""Search by meaning: vectors in Qdrant, in embedded mode (a local folder, no server).

A text becomes a vector of 384 numbers, and texts with a similar meaning get similar vectors. A
search turns the question into a vector too and returns the nearest ones.

Two collections: pieces of project documents, and facts about the user. The facts' texts are only
in SQLite (facts.py); Qdrant gets their number and vector. So a fact has one place to be wrong or
to be deleted.
"""

import hashlib
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from voiceagent.memory.facts import Fact, FactStore
from voiceagent.memory.split import split_document

DOCUMENTS = "documents"
FACTS = "facts"


@dataclass(frozen=True)
class Found:
    path: str
    headings: tuple[str, ...]
    first_line: int
    text: str
    score: float  # cosine similarity


class Index:
    """The vectors of both collections. Only one program at a time can open the folder."""

    def __init__(self, folder: Path | None, embedder):
        """`folder` None keeps everything in memory, for tests."""
        self._embedder = embedder
        self._lock = threading.RLock()  # tools run on their own threads
        if folder is None:
            self._client = QdrantClient(":memory:")
        else:
            folder.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(folder), force_disable_check_same_thread=True)

    def close(self) -> None:
        self._client.close()

    # --- Documents ---

    def update_documents(self, documents: Mapping[str, str]) -> int:
        """Make the index match these documents (path -> text). Returns how many were read again.

        Only new and changed documents are embedded; ones that no longer exist are removed.
        """
        with self._lock:
            known = self._document_hashes()
            wanted = {path: _hash(text) for path, text in documents.items()}
            for path in known:
                if known[path] != wanted.get(path):
                    self._client.delete(
                        DOCUMENTS,
                        models.Filter(
                            must=[
                                models.FieldCondition(
                                    key="path", match=models.MatchValue(value=path)
                                )
                            ]
                        ),
                    )
            changed = [path for path in documents if known.get(path) != wanted[path]]
            for path in changed:
                self._add_document(path, documents[path], wanted[path])
            return len(changed)

    def _add_document(self, path: str, text: str, digest: str) -> None:
        pieces = split_document(text)
        if not pieces:
            return
        vectors = self._embedder.embed([piece.for_search for piece in pieces])
        self._ensure(DOCUMENTS, vectors)
        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, f"{path}#{number}")),
                vector=vector.tolist(),
                payload={
                    "path": path,
                    "hash": digest,
                    "headings": list(piece.headings),
                    "first_line": piece.first_line,
                    "text": piece.text,
                },
            )
            for number, (piece, vector) in enumerate(zip(pieces, vectors, strict=True))
        ]
        self._client.upsert(DOCUMENTS, points)

    def search_documents(self, question: str, limit: int = 5) -> list[Found]:
        return [
            Found(
                path=hit.payload["path"],
                headings=tuple(hit.payload["headings"]),
                first_line=hit.payload["first_line"],
                text=hit.payload["text"],
                score=hit.score,
            )
            for hit in self._nearest(DOCUMENTS, question, limit)
        ]

    def _document_hashes(self) -> dict[str, str]:
        return {
            point.payload["path"]: point.payload["hash"]
            for point in self._all(DOCUMENTS, ["path", "hash"])
        }

    # --- Facts ---

    def set_fact(self, fact: Fact) -> None:
        with self._lock:
            vectors = self._embedder.embed([fact.text])
            self._ensure(FACTS, vectors)
            point = models.PointStruct(id=fact.id, vector=vectors[0].tolist(), payload={})
            self._client.upsert(FACTS, [point])

    def remove_fact(self, fact_id: int) -> None:
        with self._lock:
            if self._client.collection_exists(FACTS):
                self._client.delete(FACTS, [fact_id])

    def fact_ids(self) -> set[int]:
        with self._lock:
            return {point.id for point in self._all(FACTS, False)}

    def search_facts(self, question: str, limit: int) -> list[tuple[int, float]]:
        return [(hit.id, hit.score) for hit in self._nearest(FACTS, question, limit)]

    # --- Both ---

    def _ensure(self, collection: str, vectors: np.ndarray) -> None:
        if not self._client.collection_exists(collection):
            size = models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)
            self._client.create_collection(collection, vectors_config=size)

    def _nearest(self, collection: str, question: str, limit: int) -> list:
        vector = self._embedder.embed_question(question)
        with self._lock:
            if not self._client.collection_exists(collection):
                return []
            return self._client.query_points(collection, vector.tolist(), limit=limit).points

    def _all(self, collection: str, payload) -> list:
        if not self._client.collection_exists(collection):
            return []
        points, offset = [], None
        while True:
            page, offset = self._client.scroll(
                collection, limit=500, offset=offset, with_payload=payload
            )
            points += page
            if offset is None:
                return points


class Memory:
    """Long-term memory: the facts in SQLite and their vectors, always changed together."""

    def __init__(self, store: FactStore, index: Index):
        self._store = store
        self._index = index
        self._repair()

    def _repair(self) -> None:
        """SQLite decides. Fixes the index if the program was stopped between the two writes."""
        facts = {fact.id: fact for fact in self._store.all()}
        indexed = self._index.fact_ids()
        for fact_id in indexed - facts.keys():
            self._index.remove_fact(fact_id)
        for fact_id in facts.keys() - indexed:
            self._index.set_fact(facts[fact_id])

    def remember(self, text: str) -> Fact:
        fact = self._store.add(text)
        self._index.set_fact(fact)
        return fact

    def change(self, fact_id: int, text: str) -> Fact | None:
        fact = self._store.change(fact_id, text)
        if fact is not None:
            self._index.set_fact(fact)
        return fact

    def forget(self, fact_id: int) -> bool:
        deleted = self._store.delete(fact_id)
        self._index.remove_fact(fact_id)
        return deleted

    def recall(self, question: str, limit: int = 5) -> list[Fact]:
        """The facts nearest to the question, best first. They may still be unrelated."""
        found = (
            self._store.get(fact_id) for fact_id, _ in self._index.search_facts(question, limit)
        )
        return [fact for fact in found if fact is not None]

    def all(self) -> list[Fact]:
        return self._store.all()


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

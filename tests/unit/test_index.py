"""The search index with a simple stand-in for the embedding model: shared words are similar."""

import re
import zlib

import numpy as np
import pytest

from voiceagent.memory.facts import FactStore
from voiceagent.memory.index import Index, Memory


class WordEmbedder:
    def __init__(self):
        self.embedded = []

    def embed(self, texts):
        self.embedded += texts
        vectors = np.full((len(texts), 256), 1e-3)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % 256] += 1
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_question(self, question):
        return self.embed([question])[0]


DOCUMENTS = {
    "shop.md": "# Shop\nOpens in March.\n## Shipping\nIt costs twenty euros.",
    "cats.md": "# Cats\nThey sleep all day.",
}


@pytest.fixture
def index():
    index = Index(None, WordEmbedder())
    yield index
    index.close()


def open_memory(tmp_path):
    index = Index(tmp_path / "qdrant", WordEmbedder())
    return Memory(FactStore(tmp_path / "assistant.db"), index), index


def test_search_finds_the_section(index):
    index.update_documents(DOCUMENTS)
    best = index.search_documents("shipping costs", limit=2)[0]
    assert (best.path, best.headings, best.first_line) == ("shop.md", ("Shop", "Shipping"), 4)
    assert best.text == "It costs twenty euros."


def test_exact_words_are_found_when_the_meaning_is_not(index, monkeypatch):
    index.update_documents(DOCUMENTS | {"tools.md": "# Tools\nInstall ffmpeg first."})
    same = np.ones(256) / 16  # an embedding model that does not know the word
    monkeypatch.setattr(index._embedder, "embed_question", lambda question: same)
    assert index.search_documents("Is FFMPEG installed?", limit=1)[0].path == "tools.md"


@pytest.mark.parametrize("question", ['"', "a OR NOT *", "text:x", "?!", "NEAR(a b)"])
def test_search_commands_in_a_question_are_only_text(index, question):
    index.update_documents(DOCUMENTS)
    index.search_documents(question)  # must not raise


def test_word_search_also_works_after_a_restart(tmp_path):
    first = Index(tmp_path / "q", WordEmbedder())
    first.update_documents(DOCUMENTS)
    first.close()
    second = Index(tmp_path / "q", WordEmbedder())
    assert second._ids_by_words("euros")
    second.close()


def test_empty_index(index):
    assert index.search_documents("anything") == []
    assert index.search_facts("anything", 5) == []
    assert index.update_documents({"empty.md": ""}) == 1


def test_only_changed_documents_are_read_again(index):
    assert index.update_documents(DOCUMENTS) == 2
    assert index.update_documents(DOCUMENTS) == 0
    changed = DOCUMENTS | {"cats.md": "# Cats\nThey play."}
    assert index.update_documents(changed) == 1
    texts = {hit.text for hit in index.search_documents("cats", limit=10)}
    assert "They play." in texts and "They sleep all day." not in texts


def test_removed_documents_disappear(index):
    index.update_documents(DOCUMENTS)
    index.update_documents({"cats.md": DOCUMENTS["cats.md"]})
    assert {hit.path for hit in index.search_documents("shipping", limit=10)} == {"cats.md"}


def test_a_preference_survives_a_restart(tmp_path):
    memory, index = open_memory(tmp_path)
    memory.remember("Prefers tea to coffee")
    memory.remember("Lives in Berlin")
    index.close()
    memory, index = open_memory(tmp_path)
    assert memory.recall("tea or coffee", limit=1)[0].text == "Prefers tea to coffee"
    index.close()


def test_a_deleted_fact_is_gone_from_both_stores(tmp_path):
    memory, index = open_memory(tmp_path)
    fact = memory.remember("secret-4711 is my code")
    kept = memory.remember("Lives in Berlin")
    assert memory.forget(fact.id) and not memory.forget(fact.id)
    assert index.fact_ids() == {kept.id} and memory.all() == [kept]
    assert fact not in memory.recall("secret code")
    index.close()
    for file in tmp_path.rglob("*"):  # and from the files on the disk
        assert not file.is_file() or b"secret-4711" not in file.read_bytes()
    memory, index = open_memory(tmp_path)  # it does not come back either
    assert index.fact_ids() == {kept.id}
    index.close()


def test_a_changed_fact_is_found_by_its_new_text(tmp_path):
    memory, index = open_memory(tmp_path)
    fact = memory.remember("Likes tea")
    memory.remember("Lives in Berlin")
    memory.change(fact.id, "Plays chess")
    assert memory.recall("chess", limit=1)[0].text == "Plays chess"
    assert memory.change(99, "x") is None
    index.close()


def test_the_index_is_repaired_after_a_crash_between_the_two_writes(tmp_path):
    memory, index = open_memory(tmp_path)
    gone = memory.remember("Likes tea")
    index.close()
    store = FactStore(tmp_path / "assistant.db")
    store.delete(gone.id)
    new = store.add("Plays chess")
    memory, index = open_memory(tmp_path)
    assert index.fact_ids() == {new.id}
    assert memory.recall("chess") == [new]
    index.close()

import pytest

from voiceagent.memory.facts import FactStore
from voiceagent.memory.split import split_document


@pytest.fixture
def path(tmp_path):
    return tmp_path / "assistant.db"


def test_a_fact_survives_a_restart(path):
    FactStore(path).add("Prefers  tea\nto coffee")
    assert [fact.text for fact in FactStore(path).all()] == ["Prefers tea to coffee"]


def test_the_same_fact_is_kept_once(path):
    store = FactStore(path)
    first = store.add("Lives in Berlin")
    assert store.add("lives in berlin").id == first.id
    assert len(store.all()) == 1


def test_change_and_delete(path):
    store = FactStore(path)
    tea, name = store.add("Likes tea"), store.add("Is called Sam")
    assert store.change(tea.id, "Likes coffee").text == "Likes coffee"
    with pytest.raises(ValueError):
        store.change(tea.id, "Is called Sam")
    assert store.change(99, "x") is None
    assert store.delete(name.id) and not store.delete(name.id)
    assert [fact.text for fact in store.all()] == ["Likes coffee"]


def test_deleted_text_is_gone_from_the_file(path):
    store = FactStore(path)
    fact = store.add("secret-4711")
    assert b"secret-4711" in path.read_bytes()
    store.delete(fact.id)
    assert b"secret-4711" not in path.read_bytes()


def test_sql_in_a_fact_is_only_text(path):
    store = FactStore(path)
    store.add("x'); DROP TABLE facts; --")
    assert len(store.all()) == 1


@pytest.mark.parametrize("text", ["", "  \n", "\u200b"])
def test_empty_facts_are_refused(path, text):
    with pytest.raises(ValueError):
        FactStore(path).add(text)


DOCUMENT = """Intro text.

# Shop
Opens in March.

## Shipping
It costs 20 euros.

It takes two days.

```sh
# not a heading

run
```
## Returns
Within 30 days.
"""


def test_pieces_follow_the_headings():
    pieces = split_document(DOCUMENT)
    assert [piece.headings for piece in pieces] == [
        (),
        ("Shop",),
        ("Shop", "Shipping"),
        ("Shop", "Returns"),
    ]
    assert pieces[2].for_search.startswith("Shop > Shipping\nIt costs 20 euros.\n\nIt takes")
    assert "# not a heading\n\nrun" in pieces[2].text


def test_first_line_is_where_the_text_starts():
    lines = DOCUMENT.splitlines()
    for piece in split_document(DOCUMENT, max_chars=30):
        assert piece.text.splitlines()[0] in lines[piece.first_line - 1]


def test_long_text_is_cut_without_losing_words():
    words = [f"word{n}" for n in range(900)]
    for text in (" ".join(words), ". ".join(words), "\n".join(words)):
        pieces = split_document(text)
        assert all(400 < len(piece.text) <= 1_200 for piece in pieces)
        assert " ".join(piece.text for piece in pieces).split() == text.split()
    assert "".join(piece.text for piece in split_document("x" * 5_000)) == "x" * 5_000


@pytest.mark.parametrize("text", ["", "\n\n", "# Only a heading"])
def test_nothing_to_split(text):
    assert split_document(text) == []

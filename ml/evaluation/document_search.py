"""Does the document search find the right section?

    uv run --no-sync python -m ml.evaluation.document_search

Recall@5 is the share of questions for which at least one right section is among the first five
results. The documents are read from a fixed git commit, so later edits cannot change the result.
"""

import json
import subprocess
import time

from ml.evaluation.stats import confidence_interval
from voiceagent.core.settings import PROJECT_ROOT, enforce_offline
from voiceagent.memory.index import Found, Index
from voiceagent.memory.split import split_document

# The settings were chosen on the first two sets. The third was searched only afterwards.
SETS = ("document_search", "document_search_2", "document_search_3")
TARGET = 0.85


def documents_at(commit: str) -> dict[str, str]:
    def git(*args: str) -> str:
        command = ["git", *args]
        return subprocess.run(
            command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout

    names = git("ls-tree", "-r", "--name-only", commit).splitlines()
    return {name: git("show", f"{commit}:{name}") for name in names if name.endswith(".md")}


def section(headings: tuple[str, ...]) -> str:
    return " > ".join(headings[1:]) or "(top)"


def is_answer(path: str, headings: tuple[str, ...], answer: dict) -> bool:
    # A heading also stands for the sections below it.
    return path == answer["path"] and answer["heading"] in section(headings)


def rank(found: list[Found], answers: list[dict]) -> int | None:
    """Place of the first right result, counted from 1."""
    for place, hit in enumerate(found, start=1):
        if any(is_answer(hit.path, hit.headings, answer) for answer in answers):
            return place
    return None


def check(questions: list[dict], documents: dict[str, str]) -> None:
    """Every answer must name a section that exists."""
    sections = [
        (path, p.headings) for path, text in documents.items() for p in split_document(text)
    ]
    for question in questions:
        for answer in question["answers"]:
            if not any(is_answer(path, headings, answer) for path, headings in sections):
                raise ValueError(f"No such section: {answer}")


def main() -> None:
    enforce_offline()
    from voiceagent.memory.embeddings import Embedder

    embedder = Embedder()
    for name in SETS:
        measure(name, embedder)


def measure(name: str, embedder) -> None:
    data = json.loads((PROJECT_ROOT / "eval_sets" / f"{name}.json").read_text(encoding="utf-8"))
    documents = documents_at(data["documents_at_commit"])
    questions = data["questions"]
    check(questions, documents)
    index = Index(None, embedder)
    index.update_documents(documents)
    for by_words in (False, True):
        print(f"\n{name}, {'meaning and words' if by_words else 'meaning only'}")
        show(index, questions, by_words)
    index.close()


def show(index: Index, questions: list[dict], by_words: bool) -> None:
    ranks, seconds = [], []
    for question in questions:
        start = time.perf_counter()
        found = index.search_documents(question["question"], limit=5, by_words=by_words)
        seconds.append(time.perf_counter() - start)
        ranks.append(rank(found, question["answers"]))
        if ranks[-1] is None:
            print(f"  not found: {question['question']}")
    for limit in (1, 3, 5):
        hits = [int(place is not None and place <= limit) for place in ranks]
        low, high = confidence_interval(hits)
        print(f"recall@{limit}: {sum(hits)}/{len(hits)} = {sum(hits) / len(hits):.2f}"
              f" (95% interval {low:.2f} to {high:.2f})")  # fmt: skip
    print(f"target for recall@5: {TARGET}; slowest search {max(seconds) * 1000:.0f} ms")


if __name__ == "__main__":
    main()

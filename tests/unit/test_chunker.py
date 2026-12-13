import pytest

from voiceagent.tts.chunker import SentenceChunker, clean_for_speech


def chunk(pieces: list[str], **kwargs) -> list[str]:
    chunker = SentenceChunker(**kwargs)
    out = []
    for piece in pieces:
        out += chunker.push(piece)
    return out + chunker.flush()


def tokens(text: str) -> list[str]:
    """Split like an LLM tokenizer roughly would: small pieces, spaces attached."""
    return [text[i : i + 3] for i in range(0, len(text), 3)]


def test_sentences_come_out_as_soon_as_they_are_complete():
    chunker = SentenceChunker()
    assert chunker.push("Paris is the capital") == []
    assert chunker.push(".") == []  # the dot might still become "2.2": wait for a space
    assert chunker.push(" It has") == ["Paris is the capital."]
    assert chunker.flush() == ["It has"]


def test_token_by_token_stream():
    text = "Sure! The answer is 42. Do you want more? Okay."
    assert chunk(tokens(text)) == ["Sure!", "The answer is 42.", "Do you want more?", "Okay."]


@pytest.mark.parametrize(
    "text",
    [
        "Paris has about 2.2 million people.",
        "Ask Dr. Smith about it.",
        "Use a list, e.g. this one.",
        "It is in the U.S. and Canada.",
        "Written by J. K. Rowling.",
        "Version 3.12 is required.",
    ],
)
def test_no_cut_inside_numbers_or_abbreviations(text):
    assert chunk(tokens(text)) == [text]


def test_ellipsis_and_quotes_stay_with_their_sentence():
    assert chunk(tokens('He said "stop." Then... nothing.')) == [
        'He said "stop."',
        "Then...",
        "nothing.",
    ]


def test_line_breaks_end_a_chunk_and_markdown_is_removed():
    text = "Three tips:\n- **Practice** daily\n- Read `code`\n1. Build projects"
    assert chunk(tokens(text)) == ["Three tips:", "Practice daily", "Read code", "Build projects"]


def test_long_sentence_is_cut_at_a_comma():
    text = "word " * 30 + "end, " + "more " * 30 + "done."
    pieces = chunk(tokens(text), max_chars=200)
    assert len(pieces) >= 2
    assert all(len(p) <= 200 for p in pieces)
    assert " ".join(pieces).split() == text.split()


def test_punctuation_only_is_dropped():
    assert chunk(["...", "\n", "**", "\n"]) == []


def test_clean_for_speech():
    assert clean_for_speech("## Title\n**bold** and _it_") == "Title bold and it"


def test_number_at_end_of_sentence_still_cuts():
    assert chunk(tokens("The answer is 42. Next one.")) == ["The answer is 42.", "Next one."]

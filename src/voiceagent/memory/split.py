"""Split a document into pieces for search.

One vector for a whole document would blur all its topics together, and the LLM could not read the
whole document anyway. So each piece should cover one topic: we cut at headings first, then
between paragraphs, and only inside a paragraph if it is too long on its own. The embedding
model reads at most 512 tokens, so MAX_CHARS stays well below that (about 4 characters a token).

Each piece keeps the headings above it. "It costs 20 euros" alone cannot be found by a search
for "shipping"; "Shop > Shipping: It costs 20 euros" can.
"""

import re
from dataclasses import dataclass

MAX_CHARS = 1_200

HEADING = re.compile(r"(#{1,6})\s+(.+?)\s*#*$")
FENCE = re.compile(r"\s*(```|~~~)")


@dataclass(frozen=True)
class Piece:
    text: str
    headings: tuple[str, ...]  # from the title down
    first_line: int  # in the document, counted from 1

    @property
    def for_search(self) -> str:
        return " > ".join(self.headings) + "\n" + self.text if self.headings else self.text


def split_document(text: str, max_chars: int = MAX_CHARS) -> list[Piece]:
    """Split Markdown or plain text. No text is lost except headings without any text."""
    pieces: list[Piece] = []
    headings: list[tuple[int, str]] = []
    paragraphs: list[tuple[int, str]] = []  # of the current section: (first line, text)
    lines: list[str] = []  # of the current paragraph
    in_code = False

    def end_paragraph(next_line: int) -> None:
        if lines:
            paragraphs.append((next_line - len(lines), "\n".join(lines)))
            lines.clear()

    def end_section(next_line: int) -> None:
        end_paragraph(next_line)
        names = tuple(name for _, name in headings)
        pieces.extend(Piece(t, names, n) for n, t in _pack(paragraphs, max_chars))
        paragraphs.clear()

    number = 0
    for number, line in enumerate(text.splitlines(), start=1):
        if FENCE.match(line):
            in_code = not in_code
        heading = None if in_code else HEADING.match(line)  # "# note" in code is a comment
        if heading:
            end_section(number)
            level = len(heading[1])
            headings = [entry for entry in headings if entry[0] < level]
            headings.append((level, heading[2]))
        elif line.strip() or in_code:
            lines.append(line)
        else:
            end_paragraph(number)
    end_section(number + 1)
    return pieces


def _pack(paragraphs: list[tuple[int, str]], max_chars: int) -> list[tuple[int, str]]:
    """Join short paragraphs while they fit, and cut the ones that are too long."""
    packed: list[tuple[int, str]] = []
    for number, text in paragraphs:
        for offset, part in _cut(text, max_chars):
            if packed and len(packed[-1][1]) + 2 + len(part) <= max_chars:
                packed[-1] = (packed[-1][0], f"{packed[-1][1]}\n\n{part}")
            else:
                packed.append((number + offset, part))
    return packed


def _cut(text: str, max_chars: int) -> list[tuple[int, str]]:
    """Cut at the last line end, sentence end or space that fits. Returns (line offset, part)."""
    parts, start = [], 0
    while len(text) - start > max_chars:
        window = text[start : start + max_chars]
        half = max_chars // 2  # a cut too early would make tiny pieces
        ends = [window.rfind(mark, half) + len(mark) for mark in ("\n", ". ", " ")]
        ends = [end for end, mark in zip(ends, ("\n", ". ", " "), strict=True) if end > len(mark)]
        end = start + (ends[0] if ends else max_chars)
        parts.append((text.count("\n", 0, start), text[start:end].strip()))
        start = end
    parts.append((text.count("\n", 0, start), text[start:].strip()))
    return [part for part in parts if part[1]]

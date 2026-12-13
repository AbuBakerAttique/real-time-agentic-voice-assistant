"""Cut the LLM's token stream into sentences for the TTS.

Kokoro needs whole sentences to sound natural, but waiting for the whole reply would
add the full generation time to the user's wait. So each sentence goes to Kokoro as
soon as it is complete, while the LLM keeps writing the next one.

A sentence ends at . ! ? (plus any closing quotes or brackets) followed by whitespace,
or at a line break. Waiting for the whitespace means "2.2 million" is not cut: the
character after the dot is a digit. Abbreviations (Dr., e.g., U.S.), initials (J.)
and list numbers at the start of a line ("1. ") do not end a sentence. Very long
sentences are cut at a comma or space so the first audio is not held back.
"""

import re

ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "approx", "no"}
SENTENCE_END = re.compile(r"""[.!?]+["')\]]*(?=\s)|\n""")
MARKDOWN = re.compile(r"[*_`#]|^\s*(?:[-•]|\d+[.)])\s+", re.MULTILINE)


def clean_for_speech(text: str) -> str:
    """Remove markdown that would be read out or spoken as noise."""
    return " ".join(MARKDOWN.sub(" ", text).split())


def _is_not_sentence_end(buffer: str, dot: int) -> bool:
    """True for a dot after an abbreviation, an initial, or a list number ("1. ")."""
    line = buffer[:dot].rsplit("\n", 1)[-1]
    words = line.split()
    if not words:
        return False
    word = words[-1].lower().lstrip("(\"'")
    if len(words) == 1 and word.isdigit():
        return True  # numbered list item at the start of a line
    return word in ABBREVIATIONS or "." in word or (len(word) == 1 and word.isalpha())


class SentenceChunker:
    def __init__(self, max_chars: int = 200):
        self.max_chars = max_chars
        self._buffer = ""

    def push(self, text: str) -> list[str]:
        """Add generated text; return the sentences that are now complete."""
        self._buffer += text
        sentences = []
        while (cut := self._find_cut()) is not None:
            sentence = clean_for_speech(self._buffer[:cut])
            self._buffer = self._buffer[cut:].lstrip()
            if sentence and any(c.isalnum() for c in sentence):
                sentences.append(sentence)
        return sentences

    def flush(self) -> list[str]:
        """The reply has ended: return whatever is left as a final sentence."""
        rest = clean_for_speech(self._buffer)
        self._buffer = ""
        return [rest] if any(c.isalnum() for c in rest) else []

    def _find_cut(self) -> int | None:
        for match in SENTENCE_END.finditer(self._buffer):
            if match.group() == "." and _is_not_sentence_end(self._buffer, match.start()):
                continue
            return match.end()
        if len(self._buffer) > self.max_chars:
            window = self._buffer[: self.max_chars]
            for separator in (", ", "; ", ": ", " "):
                position = window.rfind(separator)
                if position > 0:
                    return position + 1
            return self.max_chars
        return None

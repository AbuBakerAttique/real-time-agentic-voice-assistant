"""Read tool calls out of the model's text output."""

import json
import re

from pydantic import BaseModel, ValidationError

_OPEN = re.compile(r"<tool_call>\s*")
_END = re.compile(r"\s*(</tool_call>|<tool_call>|\Z)")
_decoder = json.JSONDecoder()


class ToolCall(BaseModel):
    name: str
    arguments: dict


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Return every well-formed tool call. Malformed blocks are skipped, never guessed.

    The base model sometimes ends its turn without </tool_call>. That is accepted as long as the
    JSON is complete. A call cut off by the token limit has incomplete JSON and is skipped.
    """
    calls = []
    position = 0
    while match := _OPEN.search(text, position):
        position = match.end()
        try:
            data, end = _decoder.raw_decode(text, position)
            if not _END.match(text, end):
                continue
            calls.append(ToolCall.model_validate(data))
        except (json.JSONDecodeError, ValidationError):
            continue
        position = end  # text inside the arguments is never read as another call
    return calls


class ToolCallFilter:
    """Splits a token stream into text for the user and tool calls, which must not be spoken.

    Everything from the first <tool_call> on is hidden. A possible beginning of the tag, such
    as "<too", is held back until the next piece shows what it is.
    """

    TAG = "<tool_call>"

    def __init__(self):
        self._held = ""
        self.found_call = False

    def push(self, piece: str) -> str:
        """Return the text that is now certain to be for the user."""
        if self.found_call:
            return ""
        text = self._held + piece
        before, tag, _ = text.partition(self.TAG)
        if tag:
            self.found_call = True
            self._held = ""
            return before
        keep = next((n for n in range(len(self.TAG) - 1, 0, -1) if text.endswith(self.TAG[:n])), 0)
        self._held = text[len(text) - keep :]
        return text[: len(text) - keep]

    def flush(self) -> str:
        """Call at the end of the stream."""
        text, self._held = self._held, ""
        return text

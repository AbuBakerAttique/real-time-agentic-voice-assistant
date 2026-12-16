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

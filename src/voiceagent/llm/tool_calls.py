"""Read tool calls out of the model's text output."""

import json
import re

from pydantic import BaseModel, ValidationError

_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


class ToolCall(BaseModel):
    name: str
    arguments: dict


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Return every well-formed tool call. Malformed blocks are skipped, never guessed."""
    calls = []
    for block in _BLOCK.findall(text):
        try:
            calls.append(ToolCall.model_validate(json.loads(block)))
        except (json.JSONDecodeError, ValidationError):
            continue
    return calls

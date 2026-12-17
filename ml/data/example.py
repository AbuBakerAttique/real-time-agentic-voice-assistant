"""One training example, and the checks that every example has to pass.

An example is a whole conversation. The model learns every assistant message in it, except the
ones listed in `skip`: a wrong tool call must stay in the conversation, so that the model learns to
correct it, but it must not learn to make that call.
"""

import json
import re
from functools import lru_cache

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from voiceagent.llm.prompts import AGENT_SYSTEM_PROMPT
from voiceagent.tools import default_registry
from voiceagent.tools.registry import Status

# For examples with other people's tools, where our own prompt would name tools that are not there.
GENERAL_SYSTEM_PROMPT = """\
You are a helpful voice assistant. Your replies are spoken aloud.

- Answer in one to three short sentences, in plain spoken language without markdown.
- Use the tools when they fit the request. If a required value is missing, ask for it.
- If no tool can do it, say so. Never invent a result."""

PROMPTS = {"agent": AGENT_SYSTEM_PROMPT, "general": GENERAL_SYSTEM_PROMPT}
MAX_REPLY_WORDS = 70
# The test set checks these with tools the model has never seen, so they must not appear here.
HELD_OUT = re.compile(r"timer|countdown|alarm|batter|volume|\bmute", re.IGNORECASE)
# Things that sound wrong when they are read aloud.
NOT_SPOKEN = re.compile(r"\*\*|`|https?://|www\.|^\s*(?:[-*#•]|\d+[.)])\s|\n|[{}<>|]", re.MULTILINE)
our_tools = lru_cache(maxsize=1)(default_registry)
_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


class TrainExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    category: str
    group: str  # examples from the same template share it, and are never split over two files
    prompt: str = "agent"
    tools: list[dict]
    messages: list[dict]  # without the system prompt
    skip: list[int] = Field(default_factory=list)

    @property
    def user_texts(self) -> list[str]:
        return [m["content"] for m in self.messages if m["role"] == "user"]


def argument_problems(arguments: dict, parameters: dict) -> list[str]:
    """A small check against a JSON schema: names, required arguments, types and choices."""
    properties = parameters.get("properties", {})
    found = [f"unknown argument {name}" for name in arguments if name not in properties]
    found += [f"missing {name}" for name in parameters.get("required", []) if name not in arguments]
    for name, value in arguments.items():
        rule = properties.get(name, {})
        kind = _TYPES.get(rule.get("type"))
        if kind and (not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool)):
            found.append(f"{name} is not a {rule['type']}")
        if "enum" in rule and value not in rule["enum"]:
            found.append(f"{name} is not one of the choices")
    return found


def problems(example: TrainExample) -> list[str]:
    """Why this example must not be used. Empty means it is fine."""
    found = []
    offered = {tool["function"]["name"]: tool["function"] for tool in example.tools}
    ours = our_tools()
    open_calls = 0
    previous = None
    for index, message in enumerate(example.messages):
        role, content = message["role"], message["content"]
        if role == "tool":
            open_calls -= 1
            if open_calls < 0:
                found.append("a tool result without a call")
            if example.source == "ours" and json.loads(content).get("status") not in set(Status):
                found.append("tool result without a valid status")
        elif open_calls:
            found.append("a tool call without a result")
        if role == "user" and previous not in (None, "assistant"):
            found.append("a user message in the wrong place")
        if role == "assistant":
            if previous not in ("user", "tool"):
                found.append("an assistant message in the wrong place")
            calls = message.get("tool_calls", [])
            open_calls = len(calls)
            if not calls and not content.strip():
                found.append("an empty reply")
            if calls and content:
                found.append("text next to a tool call")
            if NOT_SPOKEN.search(content) or len(content.split()) > MAX_REPLY_WORDS:
                found.append("a reply that is not fit for speech")
            for call in calls if index not in example.skip else []:
                if call["name"] not in offered:
                    found.append(f"calls a tool that is not offered: {call['name']}")
                    continue
                found += argument_problems(call["arguments"], offered[call["name"]]["parameters"])
                if example.source == "ours":
                    try:
                        ours.validate(call["name"], call["arguments"])
                    except ValidationError as error:
                        found.append(f"not a valid call: {error}")
        previous = role
    if not example.messages or example.messages[0]["role"] != "user":
        found.append("does not start with the user")
    # A public example may end with a call, because it has no result. Ours never do.
    if previous != "assistant" or (open_calls and example.source == "ours"):
        found.append("does not end with the assistant")
    if any(example.messages[index]["role"] != "assistant" for index in example.skip):
        found.append("skip must point to assistant messages")
    if HELD_OUT.search(json.dumps([example.tools, example.messages])):
        found.append("mentions a held-out tool")
    return found

"""What a tool is. One definition gives the LLM's JSON schema and the validator."""

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict


class Permission(StrEnum):
    SAFE = "safe"  # runs without asking
    APPROVAL_REQUIRED = "approval_required"  # the user must say yes to every call
    FORBIDDEN = "forbidden"  # never runs and is not shown to the LLM


class ToolError(Exception):
    """A failure the LLM may read, so the message must be safe and useful to it."""


class ToolInput(BaseModel):
    """Base for arguments. Unknown arguments are an error, not silently dropped."""

    model_config = ConfigDict(extra="forbid")


class NoInput(ToolInput):
    """For tools without arguments."""


class Tool(ABC):
    """Subclasses set these attributes and implement `run`.

    `run` is called on its own thread. Python cannot kill a thread, so a timeout only stops us
    waiting for it. A tool must therefore also limit its own work (input size, file count,
    subprocess timeout).
    """

    name: ClassVar[str]
    description: ClassVar[str]
    Input: ClassVar[type[ToolInput]] = NoInput
    Output: ClassVar[type[BaseModel]]
    permission: ClassVar[Permission]  # no default: every tool has to decide
    timeout_s: ClassVar[float] = 5.0

    @abstractmethod
    def run(self, args) -> BaseModel:
        """Do the work and return an `Output`. Raise ToolError for expected failures."""

    def check(self, args) -> None:  # noqa: B027 (doing nothing is the right default)
        """Raise ToolError if the call cannot work. Runs before the user is asked, so nobody has
        to approve something that will fail anyway. Must be quick and change nothing."""

    def approval_question(self, args) -> str:
        """What the user is asked before a guarded call. Show everything that will happen."""
        return f"Run {self.name} with {args.model_dump_json()}?"

    def approval_details(self, args) -> str | None:
        """Text to show on screen with the question, when it is too long to read aloud."""
        return None

    def schema(self) -> dict:
        """The function description that goes into the LLM's prompt."""
        parameters = _without_titles(self.Input.model_json_schema())
        parameters.pop("description", None)  # the class docstring, meant for developers
        parameters.pop("additionalProperties", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }


def _without_titles(node):
    """Drop the "title" labels Pydantic adds. They cost prompt tokens and say nothing new."""
    if isinstance(node, dict):
        return {
            key: _without_titles(value)
            for key, value in node.items()
            # A parameter that is itself called "title" has a dict here, not a string.
            if not (key == "title" and isinstance(value, str))
        }
    if isinstance(node, list):
        return [_without_titles(item) for item in node]
    return node

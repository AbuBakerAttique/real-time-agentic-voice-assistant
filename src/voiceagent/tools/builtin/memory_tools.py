"""Long-term memory for the LLM: look up facts, and save or delete one after a yes.

Saving needs a yes although it looks harmless: a planted sentence in a file could otherwise make
the assistant believe something about the user in every later conversation.
"""

import sqlite3
from collections.abc import Callable

from pydantic import BaseModel, Field, field_validator

from voiceagent.memory.facts import Fact
from voiceagent.memory.index import Memory
from voiceagent.tools.base import Permission, Tool, ToolError, ToolInput


class RecallInput(ToolInput):
    question: str = Field(min_length=2, max_length=300, description="What to look for")


class RecallOutput(BaseModel):
    facts: list[str]  # nearest first; they may be unrelated


class Recall(Tool):
    name = "recall"
    description = "Look up what the user asked you to remember about them."
    Input = RecallInput
    Output = RecallOutput
    permission = Permission.SAFE

    def __init__(self, memory: Memory):
        self._memory = memory

    def run(self, args: RecallInput) -> RecallOutput:
        return RecallOutput(facts=[fact.text for fact in self._memory.recall(args.question)])


class _ChangesMemory(Tool):
    permission = Permission.APPROVAL_REQUIRED

    def __init__(self, memory: Memory, on_change: Callable[[], None] = lambda: None):
        self._memory = memory
        self._on_change = on_change  # called on the tool's thread


class RememberInput(ToolInput):
    fact: str = Field(
        min_length=2,
        max_length=300,
        description="One lasting fact about the user, for example: The user prefers tea",
    )

    @field_validator("fact")
    @classmethod
    def _visible_text_only(cls, fact: str) -> str:
        # Done before approval, so what the user confirms is exactly what is saved.
        clean = "".join(char for char in " ".join(fact.split()) if char.isprintable()).strip()
        if not clean:
            raise ValueError("The fact is empty")
        return clean


class RememberOutput(BaseModel):
    remembered: str


class Remember(_ChangesMemory):
    name = "remember"
    description = (
        "Remember a lasting fact about the user, such as a preference, for later conversations. "
        "The app asks the user to confirm."
    )
    Input = RememberInput
    Output = RememberOutput

    def approval_question(self, args: RememberInput) -> str:
        return f'Remember this about you? "{args.fact}" Yes or no?'

    def run(self, args: RememberInput) -> RememberOutput:
        try:
            fact = self._memory.remember(args.fact)
        except (sqlite3.Error, OSError):
            raise ToolError("The fact could not be saved.") from None
        self._on_change()
        return RememberOutput(remembered=fact.text)


class ForgetInput(ToolInput):
    about: str = Field(
        min_length=2, max_length=300, description="What to forget, for example: my favourite drink"
    )


class ForgetOutput(BaseModel):
    forgotten: str


class Forget(_ChangesMemory):
    name = "forget"
    description = (
        "Delete one remembered fact about the user. The app shows it and asks them to confirm."
    )
    Input = ForgetInput
    Output = ForgetOutput

    def check(self, args: ForgetInput) -> None:
        self._nearest(args)

    def approval_question(self, args: ForgetInput) -> str:
        return f'Forget this about you? "{self._nearest(args).text}" Yes or no?'

    def approval_details(self, args: ForgetInput) -> str:
        # The yes is tied to this text, so it is this fact that gets deleted and no other.
        fact = self._nearest(args)
        return f"Remembered fact {fact.id}: {fact.text}"

    def run(self, args: ForgetInput) -> ForgetOutput:
        fact = self._nearest(args)
        try:
            self._memory.forget(fact.id)
        except (sqlite3.Error, OSError):
            raise ToolError("The fact could not be deleted.") from None
        self._on_change()
        return ForgetOutput(forgotten=fact.text)

    def _nearest(self, args: ForgetInput) -> Fact:
        facts = self._memory.recall(args.about, limit=1)
        if not facts:
            raise ToolError("Nothing is remembered about the user.")
        return facts[0]

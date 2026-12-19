"""Change one place in a project file. The user sees the diff and confirms every call."""

import difflib
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from voiceagent.tools.base import Permission, Tool, ToolError, ToolInput
from voiceagent.tools.builtin.read_file import read_text
from voiceagent.tools.sandbox import Workspace

MAX_TEXT = 3_000  # a change has to stay small enough that the user really reads it


class EditFileInput(ToolInput):
    path: str = Field(min_length=1, max_length=300, description="Path inside the project")
    old_text: str = Field(
        min_length=1,
        max_length=MAX_TEXT,
        description="Exact text to replace, copied from the file. It must occur only once",
    )
    new_text: str = Field(max_length=MAX_TEXT, description="The text to put in its place")

    @field_validator("new_text")
    @classmethod
    def _visible_text_only(cls, text: str) -> str:
        # Invisible characters can make code look different from what it does.
        if visible(text) != text:
            raise ValueError("Only normal text, line breaks and tabs are allowed")
        return text


class EditFileOutput(BaseModel):
    path: str
    lines_removed: int
    lines_added: int


class EditFile(Tool):
    name = "edit_file"
    description = (
        "Change text in one file of the user's project. Read the file first. The app shows the "
        "change to the user and asks them to confirm before anything is written."
    )
    Input = EditFileInput
    Output = EditFileOutput
    permission = Permission.APPROVAL_REQUIRED
    timeout_s = 5.0

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def check(self, args: EditFileInput) -> None:
        self._plan(args)

    def approval_question(self, args: EditFileInput) -> str:
        real, before, after = self._plan(args)
        removed, added = _count(before, after)
        path = visible(self._workspace.relative(real))
        return (
            f"Change {path}? Lines removed: {removed}, lines added: {added}. "
            "The change is on your screen. Yes or no?"
        )

    def approval_details(self, args: EditFileInput) -> str:
        real, before, after = self._plan(args)
        path = self._workspace.relative(real)
        # Text from the file could hold codes that make a terminal hide or rewrite lines.
        return visible("\n".join(_diff(before, after, path)))

    def run(self, args: EditFileInput) -> EditFileOutput:
        real, before, after = self._plan(args)
        try:
            _replace(real, after)
        except OSError:
            raise ToolError("The file could not be changed.") from None
        removed, added = _count(before, after)
        return EditFileOutput(
            path=self._workspace.relative(real), lines_removed=removed, lines_added=added
        )

    def _plan(self, args: EditFileInput) -> tuple[Path, str, str]:
        """The file and its text before and after. Changes nothing."""
        real = self._workspace.open_file(args.path)
        before = read_text(real)
        old, new = args.old_text, args.new_text
        if "\r\n" in before:  # Windows line endings, which the LLM never sees
            old, new = (text.replace("\r\n", "\n").replace("\n", "\r\n") for text in (old, new))
        found = before.count(old)
        if found == 0:
            raise ToolError("old_text is not in the file. Read the file and copy it exactly.")
        if found > 1:
            raise ToolError(f"old_text occurs {found} times. Include more of the text around it.")
        if old == new:
            raise ToolError("old_text and new_text are the same.")
        return real, before, before.replace(old, new)


def visible(text: str) -> str:
    """Write every invisible character except line breaks and tabs as its code."""
    return "".join(
        char if char.isprintable() or char in "\n\t" else f"\\u{ord(char):04x}" for char in text
    )


def _lines(text: str) -> list[str]:
    # Not splitlines(): it also splits at rare characters, which would hide them.
    return text.split("\n")


def _diff(before: str, after: str, path: str) -> list[str]:
    return list(difflib.unified_diff(_lines(before), _lines(after), path, path, lineterm="", n=2))


def _count(before: str, after: str) -> tuple[int, int]:
    body = _diff(before, after, "")[2:]  # without the two lines that name the file
    return (
        sum(line.startswith("-") for line in body),
        sum(line.startswith("+") for line in body),
    )


def _replace(real: Path, text: str) -> None:
    """Write a new file and swap it in, so a crash never leaves a half-written one."""
    handle, temporary = tempfile.mkstemp(dir=real.parent, prefix=".edit-")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(text.encode("utf-8"))
        os.chmod(temporary, real.stat().st_mode & 0o777)
        os.replace(temporary, real)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise

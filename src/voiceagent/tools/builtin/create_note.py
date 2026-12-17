"""Save a note. The first tool that writes, so the user confirms every call."""

import sqlite3

from pydantic import BaseModel, Field, field_validator

from voiceagent.memory.notes import NoteStore
from voiceagent.tools.base import Permission, Tool, ToolError, ToolInput


class CreateNoteInput(ToolInput):
    text: str = Field(min_length=1, max_length=1000, description="The note, in the user's words")

    @field_validator("text")
    @classmethod
    def _visible_text_only(cls, text: str) -> str:
        # Done before approval, so what the user confirms is exactly what is saved. Invisible
        # characters could make a terminal show something other than the real text.
        words = " ".join(text.split())
        clean = "".join(char for char in words if char.isprintable())
        if not clean.strip():
            raise ValueError("The note is empty")
        return clean


class CreateNoteOutput(BaseModel):
    note_number: int
    saved_text: str


class CreateNote(Tool):
    name = "create_note"
    description = "Save a note for the user. The app asks the user to confirm before it is saved."
    Input = CreateNoteInput
    Output = CreateNoteOutput
    permission = Permission.APPROVAL_REQUIRED
    timeout_s = 5.0

    def __init__(self, store: NoteStore):
        self._store = store

    def approval_question(self, args: CreateNoteInput) -> str:
        return f'Save this note? "{args.text}" Yes or no?'

    def run(self, args: CreateNoteInput) -> CreateNoteOutput:
        try:
            number = self._store.add(args.text)
        except (sqlite3.Error, OSError):
            raise ToolError("The note could not be saved.") from None
        return CreateNoteOutput(note_number=number, saved_text=args.text)

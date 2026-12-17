import sqlite3

import pytest

from voiceagent.llm.tool_calls import ToolCall
from voiceagent.memory.notes import NoteStore
from voiceagent.tools import default_registry
from voiceagent.tools.registry import Status


@pytest.fixture
def database(tmp_path):
    return tmp_path / "storage" / "notes.db"


async def create(database, approve, **arguments):
    registry = default_registry(database=database)
    return await registry.execute(ToolCall(name="create_note", arguments=arguments), approve)


async def yes(tool, args):
    return True


async def no(tool, args):
    return False


async def test_saved_after_yes_and_still_there_after_a_restart(database):
    result = await create(database, yes, text="Call Sam")
    assert result.output == {"note_number": 1, "saved_text": "Call Sam"}
    await create(database, yes, text="Buy milk")
    assert NoteStore(database).all() == [(1, "Call Sam"), (2, "Buy milk")]


@pytest.mark.parametrize("approve", [no, None])
async def test_nothing_is_written_without_a_yes(database, approve):
    result = await create(database, approve, text="Call Sam")
    assert result.status is Status.PERMISSION_DENIED
    assert not database.exists()


async def test_the_user_confirms_exactly_what_is_saved(database):
    questions = []

    async def approve(tool, args):
        questions.append(tool.approval_question(args))
        return True

    # Carriage return, terminal escape and right-to-left override could hide the real text.
    result = await create(database, approve, text=" Call\r\nSam\x1b[2K‮ now ")
    assert questions == ['Save this note? "Call Sam[2K now" Yes or no?']
    assert result.output["saved_text"] == "Call Sam[2K now"


async def test_sql_in_a_note_is_only_text(database):
    text = "x'); DROP TABLE notes; --"
    await create(database, yes, text=text)
    assert NoteStore(database).all() == [(1, text)]


@pytest.mark.parametrize(
    "arguments", [{}, {"text": ""}, {"text": " \n"}, {"text": "a" * 1001}, {"text": "a", "to": "b"}]
)
async def test_invalid_arguments_are_refused_before_asking(database, arguments):
    async def approve(tool, args):
        raise AssertionError("must not ask")

    assert (await create(database, approve, **arguments)).status is Status.INVALID_ARGUMENTS


async def test_a_database_error_is_reported(database, monkeypatch):
    def fail(self, text):
        raise sqlite3.OperationalError("disk full at /Users/someone")

    monkeypatch.setattr(NoteStore, "add", fail)
    result = await create(database, yes, text="Call Sam")
    assert (result.status, result.error) == (Status.FAILED, "The note could not be saved.")

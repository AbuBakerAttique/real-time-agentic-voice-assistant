"""Tools the assistant can use."""

from pathlib import Path

from voiceagent.core.settings import PROJECT_ROOT
from voiceagent.memory.notes import NoteStore
from voiceagent.tools.builtin.calculate import Calculate
from voiceagent.tools.builtin.create_note import CreateNote
from voiceagent.tools.builtin.edit_file import EditFile
from voiceagent.tools.builtin.get_datetime import GetDatetime
from voiceagent.tools.builtin.git_history import GitDiff, GitLog
from voiceagent.tools.builtin.git_status import GitStatus
from voiceagent.tools.builtin.read_file import ReadFile
from voiceagent.tools.builtin.run_tests import RunTests
from voiceagent.tools.builtin.search_files import SearchFiles, SearchThenRead
from voiceagent.tools.registry import ToolRegistry
from voiceagent.tools.sandbox import Workspace

DATABASE = PROJECT_ROOT / "storage" / "assistant.db"


def default_registry(root: Path = PROJECT_ROOT, database: Path = DATABASE) -> ToolRegistry:
    """The five tools the model was trained and tested with. Changing them would make the training
    data and the published results wrong, so new tools go into `full_registry`.

    File tools can only read inside `root`. Notes go into `database`.
    """
    workspace = Workspace(root)
    return ToolRegistry(
        [
            Calculate(),
            CreateNote(NoteStore(database)),
            GetDatetime(),
            GitStatus(workspace),
            SearchFiles(workspace),
        ]
    )


def full_registry(root: Path = PROJECT_ROOT, database: Path = DATABASE) -> ToolRegistry:
    """The five tools and the newer ones for working on a project. Only `edit_file` can change
    files in `root`, and only after the user has seen the change and said yes."""
    workspace = Workspace(root)
    return ToolRegistry(
        [
            Calculate(),
            CreateNote(NoteStore(database)),
            EditFile(workspace),
            GetDatetime(),
            GitDiff(workspace),
            GitLog(workspace),
            GitStatus(workspace),
            ReadFile(workspace),
            RunTests(workspace),
            SearchThenRead(workspace),
        ]
    )

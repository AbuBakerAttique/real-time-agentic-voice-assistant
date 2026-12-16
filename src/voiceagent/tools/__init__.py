"""Tools the assistant can use."""

from pathlib import Path

from voiceagent.core.settings import PROJECT_ROOT
from voiceagent.memory.notes import NoteStore
from voiceagent.tools.builtin.calculate import Calculate
from voiceagent.tools.builtin.create_note import CreateNote
from voiceagent.tools.builtin.get_datetime import GetDatetime
from voiceagent.tools.builtin.git_status import GitStatus
from voiceagent.tools.builtin.search_files import SearchFiles
from voiceagent.tools.registry import ToolRegistry
from voiceagent.tools.sandbox import Workspace

DATABASE = PROJECT_ROOT / "storage" / "assistant.db"


def default_registry(root: Path = PROJECT_ROOT, database: Path = DATABASE) -> ToolRegistry:
    """All tools. File tools can only read inside `root`. Notes go into `database`."""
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

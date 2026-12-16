"""Tools the assistant can use."""

from pathlib import Path

from voiceagent.core.settings import PROJECT_ROOT
from voiceagent.tools.builtin.calculate import Calculate
from voiceagent.tools.builtin.get_datetime import GetDatetime
from voiceagent.tools.builtin.git_status import GitStatus
from voiceagent.tools.builtin.search_files import SearchFiles
from voiceagent.tools.registry import ToolRegistry
from voiceagent.tools.sandbox import Workspace


def default_registry(root: Path = PROJECT_ROOT) -> ToolRegistry:
    """All tools. File tools can only read inside `root`."""
    workspace = Workspace(root)
    return ToolRegistry([Calculate(), GetDatetime(), GitStatus(workspace), SearchFiles(workspace)])

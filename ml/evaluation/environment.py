"""Tools for the evaluation. They always give the same results and touch nothing real.

The calculator is the real one. The clock stands still, files and git are invented, notes only
live in memory, and the tools of `unseen_tools.json` do nothing. Names, descriptions and argument
checks are the same as in the real assistant.
"""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from ml.evaluation.test_set import UNSEEN_TOOLS
from voiceagent.memory.notes import NoteStore
from voiceagent.tools.base import NoInput, Permission, Tool, ToolInput
from voiceagent.tools.builtin.calculate import Calculate
from voiceagent.tools.builtin.create_note import CreateNote
from voiceagent.tools.builtin.get_datetime import GetDatetime
from voiceagent.tools.builtin.git_status import GitStatus, GitStatusOutput
from voiceagent.tools.builtin.search_files import FileMatch, SearchFiles, SearchFilesOutput
from voiceagent.tools.registry import ToolRegistry
from voiceagent.tools.sandbox import Workspace

NOW = datetime(2026, 10, 14, 15, 20, tzinfo=ZoneInfo("Europe/Berlin"))
NOWHERE = Path("/nonexistent")  # the real file tools would find nothing here


class MemoryNotes(NoteStore):
    def __init__(self):
        super().__init__(NOWHERE)
        self.saved: list[str] = []

    def add(self, text: str) -> int:
        self.saved.append(text)
        return len(self.saved)


class FixedSearch(SearchFiles):
    def run(self, args) -> SearchFilesOutput:
        match = FileMatch(path="src/example.py", line=12, text=f"# {args.query}")
        return SearchFilesOutput(files_found=1, matches=[match], complete=True)


class FixedGit(GitStatus):
    def run(self, args) -> GitStatusOutput:
        return GitStatusOutput(
            branch="main",
            clean=False,
            staged=0,
            modified=1,
            untracked=0,
            conflicts=0,
            unpushed_commits="1",
            files=["src/example.py"],
        )


class Done(BaseModel):
    done: bool = True


class Battery(BaseModel):
    percent: int = 64


class Minutes(ToolInput):
    minutes: int


class Percent(ToolInput):
    percent: int = Field(ge=0, le=100)


def _unseen(definition: dict) -> Tool:
    """A stand-in with exactly the description that is in the frozen file."""
    function = definition["function"]
    inputs = {"set_timer": Minutes, "set_volume": Percent}

    class Unseen(Tool):
        name = function["name"]
        description = function["description"]
        Input = inputs.get(function["name"], NoInput)
        Output = Battery if function["name"] == "get_battery" else Done
        permission = Permission.SAFE

        def run(self, args) -> BaseModel:
            return self.Output()

        def schema(self) -> dict:
            return definition

    return Unseen()


def make_registry(unseen_tools: list[str]) -> ToolRegistry:
    extra = [
        _unseen(tool)
        for tool in json.loads(UNSEEN_TOOLS.read_text(encoding="utf-8"))
        if tool["function"]["name"] in unseen_tools
    ]
    workspace = Workspace(Path(__file__).parent)  # never read: both file tools are replaced
    return ToolRegistry(
        [
            Calculate(),
            CreateNote(MemoryNotes()),
            GetDatetime(now=lambda: NOW),
            FixedGit(workspace),
            FixedSearch(workspace),
            *extra,
        ]
    )

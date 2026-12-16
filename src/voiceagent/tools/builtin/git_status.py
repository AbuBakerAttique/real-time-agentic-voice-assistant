"""Uncommitted changes in the project's git repository. Read-only."""

import os
import subprocess

from pydantic import BaseModel

from voiceagent.tools.base import NoInput, Permission, Tool, ToolError
from voiceagent.tools.sandbox import Workspace

MAX_FILES = 10

# Fixed command, no shell, and nothing from the LLM goes into it.
COMMAND = (
    "git",
    "--no-optional-locks",  # do not even refresh the index file
    # A repository's own config can name programs that git starts. Turn those off.
    "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=/dev/null",
    "status", "--porcelain=v2", "--branch", "-z",
    "--untracked-files=normal", "--ignore-submodules=all",
)  # fmt: skip


class GitStatusOutput(BaseModel):
    branch: str
    clean: bool
    staged: int
    modified: int
    untracked: int
    conflicts: int
    unpushed_commits: str
    files: list[str]  # the first few


class GitStatus(Tool):
    name = "git_status"
    description = "Show the current git branch and uncommitted changes in the user's project."
    Output = GitStatusOutput
    permission = Permission.SAFE
    timeout_s = 5.0
    git_s = 4.0  # git is a separate process, so unlike a thread it can really be killed

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def run(self, args: NoInput) -> GitStatusOutput:
        root = self._workspace.root
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", ""),
            "LC_ALL": "C",
            # Without this, git would search the parent folders for a repository.
            "GIT_CEILING_DIRECTORIES": str(root.parent),
        }
        try:
            done = subprocess.run(
                COMMAND, cwd=root, env=env, capture_output=True, timeout=self.git_s, check=False
            )
        except FileNotFoundError:
            raise ToolError("Git is not installed.") from None
        except subprocess.TimeoutExpired:
            raise ToolError("Git took too long.") from None
        if done.returncode != 0:
            raise ToolError("The project folder is not a readable git repository.")
        return parse_status(done.stdout.decode("utf-8", errors="replace"))


def parse_status(text: str) -> GitStatusOutput:
    """Read `git status --porcelain=v2 --branch -z`. Entries are separated by null bytes."""
    branch, unpushed = "unknown", "unknown, this branch does not track a remote branch"
    staged = modified = untracked = conflicts = 0
    files = []
    entries = iter(text.split("\0"))
    for entry in entries:
        kind, _, rest = entry.partition(" ")
        if kind == "#":
            key, _, value = rest.partition(" ")
            if key == "branch.head":
                branch = value
            elif key == "branch.ab":  # "+<ahead> -<behind>"
                unpushed = value.split()[0].lstrip("+")
        elif kind in ("1", "2"):
            # "1" has 7 fields between the kind and the path. "2", a rename, has 8.
            index, worktree = rest[0], rest[1]
            staged += index != "."
            modified += worktree != "."
            files.append(rest.split(" ", 7 if kind == "1" else 8)[-1])
            if kind == "2":
                next(entries, None)  # the old name
        elif kind == "u":
            conflicts += 1
            files.append(rest.split(" ", 9)[-1])
        elif kind == "?":
            untracked += 1
            files.append(rest)
    return GitStatusOutput(
        branch=branch,
        clean=not files,
        staged=staged,
        modified=modified,
        untracked=untracked,
        conflicts=conflicts,
        unpushed_commits=unpushed,
        files=files[:MAX_FILES],
    )

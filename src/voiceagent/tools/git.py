"""Run read-only git commands. No shell, and only fixed options chosen in our code."""

import os
import subprocess

from voiceagent.tools.base import ToolError
from voiceagent.tools.sandbox import Workspace

OPTIONS = (
    "--no-optional-locks",  # do not even refresh the index file
    "--no-pager",
    "--literal-pathspecs",  # a file name is a name, never a pattern
    # A repository's own config can name programs that git starts. Turn those off.
    "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=/dev/null",
)  # fmt: skip


def run_git(workspace: Workspace, *args: str, timeout_s: float, problem: str) -> str:
    """Return git's output. `problem` is what the LLM reads if git reports an error."""
    root = workspace.root
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "LC_ALL": "C",
        # Without this, git would search the parent folders for a repository.
        "GIT_CEILING_DIRECTORIES": str(root.parent),
    }
    try:
        # A separate process, so unlike a thread it can really be killed.
        done = subprocess.run(
            ("git", *OPTIONS, *args),
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError:
        raise ToolError("Git is not installed.") from None
    except subprocess.TimeoutExpired:
        raise ToolError("Git took too long.") from None
    if done.returncode != 0:
        raise ToolError(problem)
    return done.stdout.decode("utf-8", errors="replace")

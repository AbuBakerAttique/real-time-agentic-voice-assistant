"""Recent commits and uncommitted changes, for the LLM to summarise. Read-only."""

from pydantic import BaseModel, Field

from voiceagent.tools.base import NoInput, Permission, Tool, ToolInput
from voiceagent.tools.git import run_git
from voiceagent.tools.sandbox import Workspace, is_private_name

NO_COMMITS = "The project folder is not a git repository with commits."
MAX_SUBJECT_CHARS = 200
MAX_DIFF_CHARS = 5_000
MAX_FILES = 20


class GitLogInput(ToolInput):
    count: int = Field(default=5, ge=1, le=20, description="How many commits")


class Commit(BaseModel):
    id: str
    date: str
    subject: str


class GitLogOutput(BaseModel):
    commits: list[Commit]  # newest first


class GitLog(Tool):
    name = "git_log"
    description = "List the latest git commits of the user's project, newest first."
    Input = GitLogInput
    Output = GitLogOutput
    permission = Permission.SAFE
    timeout_s = 5.0

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def run(self, args: GitLogInput) -> GitLogOutput:
        # Names and email addresses of authors are left out: personal, and not needed here.
        text = run_git(
            self._workspace,
            *("log", f"--max-count={args.count}", "-z", "--no-show-signature"),
            "--format=%h%x1f%cs%x1f%s",
            timeout_s=4.0,
            problem=NO_COMMITS,
        )
        commits = []
        for entry in filter(None, text.split("\0")):
            commit, date, subject = entry.split("\x1f", 2)
            commits.append(Commit(id=commit, date=date, subject=subject[:MAX_SUBJECT_CHARS]))
        return GitLogOutput(commits=commits)


class GitDiffOutput(BaseModel):
    files_changed: int
    files: list[str]  # the first few
    private_files_left_out: int
    diff: str
    complete: bool  # False: the diff was cut


class GitDiff(Tool):
    name = "git_diff"
    description = "Show the uncommitted changes in tracked files of the user's project as a diff."
    Output = GitDiffOutput
    permission = Permission.SAFE
    timeout_s = 8.0

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def run(self, args: NoInput) -> GitDiffOutput:
        names = [name for name in self._diff("--name-only", "-z").split("\0") if name]
        files = [name for name in names if not is_private_name(name)]
        diff = self._diff("--unified=2", "--", *files[:MAX_FILES]) if files else ""
        return GitDiffOutput(
            files_changed=len(names),
            files=files[:MAX_FILES],
            private_files_left_out=len(names) - len(files),
            diff=diff[:MAX_DIFF_CHARS],
            complete=len(diff) <= MAX_DIFF_CHARS and len(files) <= MAX_FILES,
        )

    def _diff(self, *args: str) -> str:
        # Two options that stop git from starting diff programs named in the repository. Renames
        # are off so that a private file cannot appear under a new name's entry. The paths are
        # relative to the project even if it is a subfolder of a repository.
        return run_git(
            self._workspace,
            *("diff", "HEAD", "--no-ext-diff", "--no-textconv", "--no-renames"),
            *("--no-color", "--ignore-submodules=all", "--relative"),
            *args,
            timeout_s=3.5,
            problem=NO_COMMITS,
        )

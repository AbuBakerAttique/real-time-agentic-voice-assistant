"""Read part of a project file, so the LLM can explain or review it. Read-only."""

from pydantic import BaseModel, Field

from voiceagent.tools.base import Permission, Tool, ToolError, ToolInput
from voiceagent.tools.sandbox import Workspace

MAX_FILE_BYTES = 1_000_000
MAX_LINES = 150
MAX_CHARS = 6_000  # about 1,500 tokens


class ReadFileInput(ToolInput):
    path: str = Field(
        min_length=1,
        max_length=300,
        description="Path inside the project, for example src/app.py",
    )
    start_line: int = Field(default=1, ge=1, description="First line to read")


class ReadFileOutput(BaseModel):
    path: str
    first_line: int
    last_line: int
    total_lines: int
    text: str


class ReadFile(Tool):
    name = "read_file"
    description = "Read a text file in the user's project, to explain, review or summarise it."
    Input = ReadFileInput
    Output = ReadFileOutput
    permission = Permission.SAFE
    timeout_s = 5.0

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def run(self, args: ReadFileInput) -> ReadFileOutput:
        real = self._workspace.open_file(args.path)
        lines = read_text(real).splitlines()
        if lines and args.start_line > len(lines):
            raise ToolError(f"The file has only {len(lines)} lines.")
        text, last = "", args.start_line - 1
        for line in lines[last : last + MAX_LINES]:
            if len(text) + len(line) + 1 > MAX_CHARS:
                if not text:
                    raise ToolError(f"Line {args.start_line} is too long to read.")
                break
            text += line + "\n"
            last += 1
        return ReadFileOutput(
            path=self._workspace.relative(real),
            first_line=args.start_line,
            last_line=last,
            total_lines=len(lines),
            text=text,
        )


def read_text(real) -> str:
    """The whole file with its line endings unchanged. Only UTF-8 text of a sensible size."""
    try:
        if real.stat().st_size > MAX_FILE_BYTES:
            raise ToolError("The file is too large.")
        content = real.read_bytes()
    except OSError:
        raise ToolError("The file could not be read.") from None
    if b"\0" in content:
        raise ToolError("That is not a text file.")
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        raise ToolError("That is not a text file.") from None

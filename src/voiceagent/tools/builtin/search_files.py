"""Find project files by name or content. Read-only."""

import re
import time
from pathlib import Path

from pydantic import BaseModel, Field

from voiceagent.tools.base import Permission, Tool, ToolError, ToolInput
from voiceagent.tools.sandbox import Workspace

MAX_RESULTS = 5
MAX_FILE_BYTES = 1_000_000
MAX_LINE_CHARS = 160


class SearchFilesInput(ToolInput):
    query: str = Field(
        min_length=2,
        max_length=100,
        description="One or a few key words, for example loudness gate",
    )


class FileMatch(BaseModel):
    path: str
    line: int | None = None  # None: only the file name matched
    text: str | None = None


class SearchFilesOutput(BaseModel):
    files_found: int
    matches: list[FileMatch]  # the best few
    complete: bool  # False: time ran out before every file was read


class SearchFiles(Tool):
    name = "search_files"
    description = "Search the user's project files by file name and content."
    Input = SearchFilesInput
    Output = SearchFilesOutput
    permission = Permission.SAFE
    timeout_s = 5.0
    search_s = 4.0  # stop by ourselves before the timeout and return what was found

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def run(self, args: SearchFilesInput) -> SearchFilesOutput:
        # "prompt cache" also finds prompt_cache and prompt-cache.
        words = [_stem(word) for word in re.findall(r"[^\W_]+", args.query.lower())]
        if not words:
            raise ToolError("The query needs at least one word.")

        deadline = time.monotonic() + self.search_s
        complete = True
        ranked = []
        for real in self._workspace.files():
            if time.monotonic() > deadline:
                complete = False
                break
            path = self._workspace.relative(real)
            # The path may supply some of the words: in chunker.py, a line with "sentence" is
            # enough for "sentence chunking".
            missing = [word for word in words if word not in path.lower()]
            lines = _matching_lines(real, missing or words)
            if lines or not missing:
                number, text = lines[0] if lines else (None, None)
                match = FileMatch(path=path, line=number, text=text)
                in_name = sum(word in real.name.lower() for word in words)
                ranked.append((-in_name, -len(lines), path, match))

        # Most words in the file name first, then the files with the most matching lines.
        ranked.sort(key=lambda entry: entry[:3])
        return SearchFilesOutput(
            files_found=len(ranked),
            matches=[entry[3] for entry in ranked[:MAX_RESULTS]],
            complete=complete,
        )


class SearchThenReadOutput(SearchFilesOutput):
    next_step: str = "These are single lines, not whole files. Call read_file to see the contents."


class SearchThenRead(SearchFiles):
    """For when `read_file` is available too. The fine-tuned model learned searching without it,
    so it tends to answer from the one line it found. The result reminds it to open the file."""

    description = "Find project files by name or content. Use read_file for what is in them."
    Output = SearchThenReadOutput

    def run(self, args: SearchFilesInput) -> SearchThenReadOutput:
        return SearchThenReadOutput(**super().run(args).model_dump())


def _stem(word: str) -> str:
    """Cut common endings, so a spoken "chunking" also finds "chunker" and "chunks"."""
    for ending in ("ing", "ers", "er", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word.removesuffix(ending)
    return word


def _has_all(words: list[str], text: str) -> bool:
    text = text.lower()
    return all(word in text for word in words)


def _matching_lines(path: Path, words: list[str]) -> list[tuple[int, str]]:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return []
        content = path.read_bytes()
    except OSError:
        return []
    if b"\0" in content:  # binary
        return []
    lines = content.decode("utf-8", errors="replace").splitlines()
    return [
        (number, line.strip()[:MAX_LINE_CHARS])
        for number, line in enumerate(lines, start=1)
        if _has_all(words, line)
    ]

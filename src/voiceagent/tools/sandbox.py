"""Keeps file access inside one folder, and away from the private files in it."""

import os
from collections.abc import Iterator
from fnmatch import fnmatch
from pathlib import Path

from voiceagent.tools.base import ToolError

# Large, generated or personal. Hidden files and folders (.env, .git, .venv) are skipped too.
SKIPPED_FOLDERS = {
    "__pycache__", "build", "data", "dist", "logs", "mlruns", "models", "node_modules",
    "recordings", "storage", "venv",
}  # fmt: skip
# Things that must not end up in a prompt or be read aloud, and lock files, which are only noise.
SKIPPED_FILES = (
    ".*", "*.pem", "*.key", "*.p12", "*.pfx", "credentials*", "secrets*", "*token*.txt",
    "id_rsa*", "id_ed25519*", "*.db", "*.sqlite*", "*.lock",
)  # fmt: skip


class Workspace:
    """The only folder that tools may use."""

    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)

    def resolve(self, path: str | Path) -> Path:
        """Return the real location of an existing path, or raise ToolError if it is outside.

        Symlinks and ".." are followed first and the real location is checked afterwards.
        Checking the text of the path would miss a harmless looking link that points elsewhere.
        """
        try:
            real = (self.root / path).resolve(strict=True)
        except (OSError, ValueError, RuntimeError):  # missing, null byte, link loop
            raise ToolError("No such file in the project folder.") from None
        if not real.is_relative_to(self.root):
            raise ToolError("That path is outside the project folder.")
        return real

    def is_private(self, real: Path) -> bool:
        """True for files that tools must not show. Give it the real location, not a link:
        notes.txt may be a link to .env in the same project."""
        return is_private_name(self.relative(real))

    def open_file(self, path: str) -> Path:
        """Like `resolve`, but only for a normal file that is not private."""
        real = self.resolve(path)
        if self.is_private(real):
            raise ToolError("That file is private, so tools cannot use it.")
        if not real.is_file():  # a folder, or a pipe, which would block forever
            raise ToolError("That is not a file.")
        return real

    def files(self) -> Iterator[Path]:
        """The real location of every normal file that is not private."""
        seen = set()
        # os.walk does not enter linked folders. Linked files are checked by the workspace.
        for folder, subfolders, names in os.walk(self.root):
            subfolders[:] = sorted(name for name in subfolders if not skip_folder(name))
            for name in sorted(names):
                try:
                    real = self.resolve(Path(folder) / name)
                except ToolError:
                    continue
                if self.is_private(real):
                    continue
                if real not in seen and real.is_file():  # not a pipe, which would block forever
                    seen.add(real)
                    yield real

    def relative(self, real: Path) -> str:
        return real.relative_to(self.root).as_posix()


def skip_folder(name: str) -> bool:
    return name.startswith(".") or name.lower() in SKIPPED_FOLDERS


def is_private_name(path: str) -> bool:
    """The same rule for a path inside the project that may no longer exist."""
    *folders, name = path.split("/")
    return any(fnmatch(name.lower(), pattern) for pattern in SKIPPED_FILES) or any(
        skip_folder(folder) for folder in folders
    )

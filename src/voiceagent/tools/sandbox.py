"""Keeps file access inside one folder."""

from pathlib import Path

from voiceagent.tools.base import ToolError


class Workspace:
    """The only folder that tools may read."""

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

    def relative(self, real: Path) -> str:
        return real.relative_to(self.root).as_posix()

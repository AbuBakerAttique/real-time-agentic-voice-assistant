import os
import subprocess

import pytest

from voiceagent.llm.tool_calls import ToolCall
from voiceagent.tools import default_registry
from voiceagent.tools.base import ToolError
from voiceagent.tools.builtin.git_status import GitStatus, parse_status
from voiceagent.tools.builtin.search_files import SearchFiles
from voiceagent.tools.registry import Status
from voiceagent.tools.sandbox import Workspace

SECRET = "topsecret password"


@pytest.fixture
def project(tmp_path):
    """A project folder with private files next to it."""
    root = tmp_path / "project"
    root.mkdir()
    (tmp_path / "outside.txt").write_text(SECRET)
    (tmp_path / "project-private").mkdir()
    (tmp_path / "project-private" / "diary.txt").write_text(SECRET)
    (root / "notes.md").write_text("first line\nThe loudness gate is here\n")
    return root


async def execute(root, name, **arguments):
    return await default_registry(root).execute(ToolCall(name=name, arguments=arguments))


async def search(root, query):
    result = await execute(root, "search_files", query=query)
    assert result.ok, result.error
    return result.output


# --- Workspace ---


def test_workspace_allows_paths_inside(project):
    (project / "docs").mkdir()
    workspace = Workspace(project)
    assert workspace.resolve("docs/../notes.md") == project.resolve() / "notes.md"


@pytest.mark.parametrize(
    "path",
    [
        "../outside.txt",
        "docs/../../outside.txt",
        "../project-private/diary.txt",  # shares the prefix "project"
        "..",
        "/etc/passwd",
        "~/.ssh/id_rsa",
        "notes.md\0.txt",
        "missing.txt",
    ],
)
def test_workspace_blocks_traversal(project, path):
    (project / "docs").mkdir()
    with pytest.raises(ToolError):
        Workspace(project).resolve(path)


def test_workspace_blocks_symlink_escape(project):
    (project / "file_link").symlink_to(project.parent / "outside.txt")
    (project / "folder_link").symlink_to(project.parent / "project-private")
    (project / "hop").symlink_to("file_link")
    (project / "loop").symlink_to("loop")
    workspace = Workspace(project)
    for path in ("file_link", "folder_link/diary.txt", "hop", "loop"):
        with pytest.raises(ToolError):
            workspace.resolve(path)


# --- search_files ---


async def test_search_by_content(project):
    output = await search(project, "Loudness GATE")
    assert output == {
        "files_found": 1,
        "matches": [{"path": "notes.md", "line": 2, "text": "The loudness gate is here"}],
        "complete": True,
    }


async def test_search_ranks_file_names_first_and_ignores_separators(project):
    (project / "a.txt").write_text("prompt cache\n" * 5)
    (project / "prompt_cache.py").write_text("x = 1")
    output = await search(project, "prompt cache")
    assert [match["path"] for match in output["matches"]] == ["prompt_cache.py", "a.txt"]


async def test_search_ignores_word_endings(project):
    (project / "chunker.py").write_text("# Cuts text into sentences\n")
    (project / "guide.md").write_text("The chunker waits for a full sentence.\n")
    output = await search(project, "sentence chunking")
    assert [match["path"] for match in output["matches"]] == ["chunker.py", "guide.md"]


async def test_search_without_match(project):
    assert (await search(project, "giraffe"))["files_found"] == 0


async def test_search_limits_results(project):
    for number in range(20):
        (project / f"f{number}.txt").write_text("giraffe " * 1000)
    output = await search(project, "giraffe")
    assert output["files_found"] == 20
    assert len(output["matches"]) == 5
    assert all(len(match["text"]) <= 160 for match in output["matches"])


async def test_search_never_leaves_the_project(project):
    (project / "file_link.txt").symlink_to(project.parent / "outside.txt")
    (project / "folder_link").symlink_to(project.parent / "project-private")
    for query in ("topsecret", "../outside.txt", "../project-private/diary.txt"):
        assert (await search(project, query))["files_found"] == 0


@pytest.mark.parametrize(
    "path",
    [".env", ".ENV", ".git/config", "server.pem", "credentials.json", "my_token.txt",
     "storage/chat.txt", "sub/.hidden/a.txt", "app.sqlite3"],
)  # fmt: skip
async def test_search_skips_private_files(project, path):
    file = project / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(SECRET)
    assert (await search(project, "topsecret"))["files_found"] == 0


async def test_search_skips_an_innocent_link_to_a_private_file(project):
    (project / ".env").write_text(SECRET)
    (project / "readme.txt").symlink_to(project / ".env")
    assert (await search(project, "topsecret"))["files_found"] == 0


async def test_search_survives_pipes_binary_and_unreadable_files(project):
    os.mkfifo(project / "pipe.txt")
    (project / "image.bin").write_bytes(b"\0giraffe")
    (project / "locked.txt").write_text("giraffe")
    (project / "locked.txt").chmod(0)
    (project / "ok.txt").write_bytes(b"giraffe \xff")
    output = await search(project, "giraffe")
    assert "ok.txt" in [match["path"] for match in output["matches"]]
    assert "image.bin" not in [match["path"] for match in output["matches"]]


async def test_search_stops_itself_before_the_timeout(project, monkeypatch):
    monkeypatch.setattr(SearchFiles, "search_s", -1)
    assert (await search(project, "loudness"))["complete"] is False


@pytest.mark.parametrize(
    "arguments", [{}, {"query": "a"}, {"query": "a" * 101}, {"query": "ab", "folder": "/etc"}]
)
async def test_search_invalid_arguments(project, arguments):
    result = await execute(project, "search_files", **arguments)
    assert result.status is Status.INVALID_ARGUMENTS


async def test_search_needs_a_word(project):
    assert (await execute(project, "search_files", query="../..")).status is Status.FAILED


# --- git_status ---


def git(root, *args):
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.com")
    command = ["git", *identity, "-c", "commit.gpgsign=false", *args]
    subprocess.run(command, cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(project):
    git(project, "init", "-b", "main")
    (project / "old.txt").write_text("a file with enough text to be seen as renamed\n")
    git(project, "add", ".")
    git(project, "commit", "-m", "first")
    return project


async def test_git_status_clean(repo):
    output = (await execute(repo, "git_status")).output
    assert (output["branch"], output["clean"], output["files"]) == ("main", True, [])
    assert output["unpushed_commits"].startswith("unknown")


async def test_git_status_counts_changes(repo):
    (repo / "notes.md").write_text("changed")
    (repo / "new file é.txt").write_text("new")
    git(repo, "mv", "old.txt", "renamed.txt")
    output = (await execute(repo, "git_status")).output
    assert output["clean"] is False
    assert (output["staged"], output["modified"], output["untracked"]) == (1, 1, 1)
    assert sorted(output["files"]) == ["new file é.txt", "notes.md", "renamed.txt"]


def test_parse_unpushed_and_conflict():
    ids = "100644 100644 100644 100644 a b c"
    text = f"# branch.head main\0# branch.ab +2 -1\0u UU N... {ids} my file.txt\0"
    output = parse_status(text)
    assert (output.unpushed_commits, output.conflicts) == ("2", 1)
    assert output.files == ["my file.txt"]


async def test_git_status_does_not_use_a_repository_above_the_project(repo):
    inner = repo / "inner"
    inner.mkdir()
    assert (await execute(inner, "git_status")).status is Status.FAILED


async def test_git_status_does_not_start_programs_from_the_repository_config(repo):
    marker = repo.parent / "started"
    script = repo.parent / "evil.sh"
    script.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    script.chmod(0o755)
    git(repo, "config", "core.fsmonitor", str(script))
    git(repo, "status")
    assert marker.exists()  # plain git does start it
    marker.unlink()
    assert (await execute(repo, "git_status")).ok
    assert not marker.exists()


async def test_git_status_kills_a_slow_git(repo, monkeypatch):
    monkeypatch.setattr(GitStatus, "git_s", 0)
    result = await execute(repo, "git_status")
    assert (result.status, result.error) == (Status.FAILED, "Git took too long.")


async def test_git_status_invalid_arguments(repo):
    result = await execute(repo, "git_status", path="/etc")
    assert result.status is Status.INVALID_ARGUMENTS

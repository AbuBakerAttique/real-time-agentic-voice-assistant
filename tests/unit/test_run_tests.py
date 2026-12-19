"""The part of run_tests that needs no Docker. The box itself: tests/integration/test_sandbox.py"""

import subprocess

import pytest
from test_file_tools import SECRET, project  # noqa: F401 (fixture)

from voiceagent.llm.tool_calls import ToolCall
from voiceagent.tools import full_registry
from voiceagent.tools.base import ToolError
from voiceagent.tools.builtin import run_tests
from voiceagent.tools.builtin.run_tests import RunTests, RunTestsInput
from voiceagent.tools.registry import Status
from voiceagent.tools.sandbox import Workspace


def fake_docker(monkeypatch, code=0, error=b""):
    done = subprocess.CompletedProcess((), code, b"", error)
    monkeypatch.setattr(run_tests, "_docker", lambda *args, timeout_s: done)


async def test_nothing_runs_without_a_yes(project, monkeypatch):  # noqa: F811
    fake_docker(monkeypatch)
    monkeypatch.setattr(RunTests, "run", lambda self, args: pytest.fail("it ran"))
    result = await full_registry(project).execute(ToolCall(name="run_tests", arguments={}))
    assert result.status is Status.PERMISSION_DENIED


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (b"Error: No such image: voiceagent-sandbox:1", "build_sandbox.sh"),
        (b"failed to connect to the docker API", "Start Docker Desktop"),
    ],
)
async def test_missing_docker_is_explained_before_asking(
    project,  # noqa: F811
    monkeypatch,
    error,
    expected,
):
    fake_docker(monkeypatch, 1, error)
    registry, call = full_registry(project), ToolCall(name="run_tests", arguments={})
    assert registry.approval_request(call) is None
    assert expected in (await registry.execute(call)).error


@pytest.mark.parametrize("path", ["..", "/etc", ".git", "missing", "storage"])
def test_paths_outside_or_private_are_refused(project, path):  # noqa: F811
    (project / ".git").mkdir()
    (project / "storage").mkdir()
    with pytest.raises(ToolError):
        RunTests(Workspace(project)).approval_question(RunTestsInput(path=path))


def test_the_copy_has_no_private_files(project, tmp_path):  # noqa: F811
    (project / ".env").write_text(SECRET)
    (project / "config.txt").symlink_to(project / ".env")
    (project / "outside.txt").symlink_to(project.parent / "outside.txt")
    (project / "src").mkdir()
    (project / "src" / "a.py").write_text("x = 1")
    copy = tmp_path / "box" / "copy"
    copy.parent.mkdir()
    RunTests(Workspace(project))._copy_project(copy)
    names = sorted(str(p.relative_to(copy)) for p in copy.rglob("*") if p.is_file())
    assert names == ["notes.md", "src/a.py"]


def test_a_too_large_project_is_refused(project, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(run_tests, "MAX_COPY_BYTES", 10)
    with pytest.raises(ToolError, match="too large"):
        RunTests(Workspace(project))._copy_project(tmp_path / "copy")

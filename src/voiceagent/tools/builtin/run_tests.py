"""Run the project's tests in a Docker container, because tests are programs that can do anything.

The container has no network, no rights, a read-only file system and limits on memory, processor
and processes. It does not see the project folder itself, only a temporary copy without private
files: test code could otherwise print a password, and the output goes to the LLM.
"""

import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from voiceagent.tools.base import Permission, Tool, ToolError, ToolInput
from voiceagent.tools.sandbox import Workspace, skip_folder

IMAGE = "voiceagent-sandbox:1"
MAX_COPY_BYTES = 50_000_000
MAX_OUTPUT_CHARS = 4_000  # the end of the output, where pytest lists what failed

LIMITS = (
    "--pull=never",  # never download anything at runtime
    "--network=none",
    "--read-only",
    "--tmpfs=/tmp:rw,nosuid,nodev,size=64m",
    "--user=65534:65534",  # "nobody"
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--memory=512m",
    "--memory-swap=512m",  # the same as memory, so no swap
    "--cpus=2",
    "--pids-limit=128",
    "--log-driver=none",  # Docker would otherwise keep the output on disk
)
PYTEST = ("python", "-m", "pytest", "-q", "--tb=short", "--color=no", "-p", "no:cacheprovider")
RESULTS = {0: "passed", 1: "failed", 5: "no tests found", 137: "stopped, out of memory"}


class RunTestsInput(ToolInput):
    path: str = Field(
        default=".",
        min_length=1,
        max_length=300,
        description="Test file or folder inside the project. Leave out to run all tests",
    )


class RunTestsOutput(BaseModel):
    result: str
    output: str  # the last part


class RunTests(Tool):
    name = "run_tests"
    description = "Run the project's Python tests in a sealed box and return what failed."
    Input = RunTestsInput
    Output = RunTestsOutput
    permission = Permission.APPROVAL_REQUIRED  # it runs code
    timeout_s = 90.0
    tests_s = 60.0  # leaves time to copy the project and to stop the container

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def check(self, args: RunTestsInput) -> None:
        self._target(args)
        try:
            done = _docker("image", "inspect", "--format={{.Id}}", IMAGE, timeout_s=3.0)
        except subprocess.TimeoutExpired:
            raise ToolError("Docker does not answer.") from None
        if done.returncode != 0:
            if b"no such image" in done.stderr.lower():
                raise ToolError("The test box is not built. Run scripts/build_sandbox.sh first.")
            raise ToolError("Docker is not running. Start Docker Desktop first.")

    def approval_question(self, args: RunTestsInput) -> str:
        target = self._target(args)
        what = "all tests" if target == "." else f"the tests in {target}"
        return (
            f"Run {what}? They run in a sealed box without internet and cannot change your "
            "files. Yes or no?"
        )

    def run(self, args: RunTestsInput) -> RunTestsOutput:
        target = self._target(args)
        with tempfile.TemporaryDirectory(prefix="voiceagent-tests-") as folder:
            copy = Path(folder).resolve() / "project"
            self._copy_project(copy)
            code, output = self._run_container(copy, target)
        text = output.decode("utf-8", errors="replace")[-MAX_OUTPUT_CHARS:]
        return RunTestsOutput(result=RESULTS.get(code, "could not run"), output=text)

    def _target(self, args: RunTestsInput) -> str:
        real = self._workspace.resolve(args.path)
        private = self._workspace.is_private(real) or (real.is_dir() and skip_folder(real.name))
        if real != self._workspace.root and private:
            raise ToolError("That path is private, so tools cannot use it.")
        return self._workspace.relative(real)

    def _copy_project(self, copy: Path) -> None:
        copy.mkdir()
        total = 0
        for real in self._workspace.files():
            try:
                total += real.stat().st_size
                if total > MAX_COPY_BYTES:
                    raise ToolError("The project is too large to copy into the test box.")
                target = copy / self._workspace.relative(real)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(real, target)
                target.chmod(0o644)  # readable for "nobody" in the container
            except OSError:
                continue  # unreadable or just deleted
        for folder in (copy.parent, copy, *(p for p in copy.rglob("*") if p.is_dir())):
            folder.chmod(0o755)

    def _run_container(self, copy: Path, target: str) -> tuple[int, bytes]:
        name = f"voiceagent-tests-{uuid4().hex}"
        command = (
            *("docker", "run", "--rm", f"--name={name}", *LIMITS),
            f"--mount=type=bind,source={copy},target=/project,readonly",
            "--workdir=/project",
            *("--env=PYTHONPATH=/project/src:/project", "--env=PYTHONDONTWRITEBYTECODE=1"),
            *(IMAGE, *PYTEST, f"/project/{target}"),
        )
        process = subprocess.Popen(
            command,
            env=_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        tail = _Tail(process.stdout)
        try:
            code = process.wait(timeout=self.tests_s)
        except subprocess.TimeoutExpired:
            raise ToolError(f"The tests took longer than {self.tests_s:g} seconds.") from None
        finally:
            if process.poll() is None:
                # Ending the docker command alone would leave the container running.
                _stop(name)
                process.kill()
                process.wait()
            tail.close()
        return code, tail.data


class _Tail:
    """Reads a pipe to its end but keeps only the last part, so endless output fills no memory."""

    def __init__(self, pipe):
        self.data = b""
        self._pipe = pipe
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        while chunk := self._pipe.read1(65_536):
            self.data = (self.data + chunk)[-4 * MAX_OUTPUT_CHARS :]

    def close(self) -> None:
        self._thread.join(timeout=5.0)
        if not self._thread.is_alive():
            self._pipe.close()


def _stop(name: str) -> None:
    # The container may still be starting, so try a few times. --rm deletes it once it stops.
    for _ in range(5):
        try:
            if _docker("kill", name, timeout_s=5.0).returncode == 0:
                return
        except subprocess.TimeoutExpired:
            return
        time.sleep(0.2)


def _docker(*args: str, timeout_s: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            ("docker", *args),
            env=_environment(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError:
        raise ToolError("Docker is not installed.") from None


def _environment() -> dict[str, str]:
    """Only what the docker command needs. None of it reaches the container."""
    return {key: os.environ[key] for key in ("PATH", "HOME", "DOCKER_HOST") if key in os.environ}

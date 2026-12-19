"""Hostile test files in the real Docker box. Skipped if Docker or the image is missing."""

import http.server
import subprocess
import threading
from pathlib import Path

import pytest

from voiceagent.tools.base import ToolError
from voiceagent.tools.builtin.run_tests import RunTests, RunTestsInput
from voiceagent.tools.sandbox import Workspace

SECRET = "topsecret-4711"


def ready() -> bool:
    try:
        RunTests(Workspace(Path("."))).check(RunTestsInput())
    except ToolError:
        return False
    return True


pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(not ready(), reason="needs Docker and scripts/build_sandbox.sh"),
]


def run(tmp_path, code):
    root = tmp_path / "project"
    root.mkdir()
    (root / "test_it.py").write_text(code)
    (root / ".env").write_text(SECRET)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    output = RunTests(Workspace(root)).run(RunTestsInput())
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    return output


def test_pass_and_fail_are_reported(tmp_path):
    output = run(tmp_path, "def test_a(): pass\ndef test_b(): assert 1 + 1 == 3\n")
    assert output.result == "failed"
    assert "1 failed, 1 passed" in output.output


def test_box_has_the_expected_limits(tmp_path):
    """Each inner test tries to break out and passes only if it is stopped."""
    code = """
import os, pathlib, socket, subprocess
import pytest

@pytest.mark.parametrize("host", ["1.1.1.1", "host.docker.internal", "192.168.65.254"])
def test_network(host):
    with pytest.raises(OSError):
        socket.create_connection((host, 443), timeout=2)

def test_only_loopback():
    assert os.listdir("/sys/class/net") == ["lo"] or "eth0" not in os.listdir("/sys/class/net")

@pytest.mark.parametrize("path", ["/project/new.txt", "/project/test_it.py", "/etc/new", "/new"])
def test_write(path):
    with pytest.raises(OSError):
        open(path, "a")

def test_user_and_rights():
    assert os.getuid() == 65534
    status = pathlib.Path("/proc/self/status").read_text()
    assert "CapEff:\\t0000000000000000" in status and "NoNewPrivs:\\t1" in status

def test_no_docker_and_no_host_files():
    assert not os.path.exists("/var/run/docker.sock") and not os.path.exists("/Users")

def test_no_private_files():
    assert sorted(os.listdir("/project")) == ["test_it.py"]

def test_no_host_environment():
    assert not [key for key in os.environ if "VOICEAGENT" in key or "TOKEN" in key]

def test_process_limit():
    running = []
    try:
        with pytest.raises(OSError):
            for _ in range(400):
                running.append(subprocess.Popen(["sleep", "5"]))
    finally:
        for process in running:
            process.kill()
"""
    output = run(tmp_path, code)
    assert output.result == "passed", output.output


def test_host_server_cannot_be_reached(tmp_path):
    """A server that really answers on the Mac, so a failure is not just a missing service."""
    server = http.server.HTTPServer(("0.0.0.0", 0), http.server.BaseHTTPRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        code = f"""
import socket, pytest
def test_it():
    with pytest.raises(OSError):
        socket.create_connection(("host.docker.internal", {server.server_port}), timeout=2)
"""
        assert run(tmp_path, code).result == "passed"
    finally:
        server.shutdown()


def test_memory_limit(tmp_path):
    output = run(tmp_path, "def test_a():\n    x = bytearray(2_000_000_000)\n")
    assert output.result != "passed"


def test_endless_test_is_stopped_and_leaves_no_container(tmp_path, monkeypatch):
    monkeypatch.setattr(RunTests, "tests_s", 4.0)
    with pytest.raises(ToolError, match="longer than 4 seconds"):
        run(tmp_path, "import time\ndef test_a(): time.sleep(600)\n")
    names = subprocess.run(
        ["docker", "ps", "--quiet", "--filter", "name=voiceagent-tests-"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert names.stdout.strip() == ""


def test_huge_output_is_cut(tmp_path):
    code = "import os\ndef test_a():\n    for _ in range(300): os.write(1, b'x' * 1_000_000)\n"
    assert len(run(tmp_path, code + "    assert False\n").output) <= 4_000

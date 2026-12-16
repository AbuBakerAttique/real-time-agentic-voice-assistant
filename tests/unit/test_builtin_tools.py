import threading
from datetime import datetime, timedelta, timezone

import pytest

from voiceagent.llm.tool_calls import ToolCall
from voiceagent.memory.notes import NoteStore
from voiceagent.tools import default_registry
from voiceagent.tools.base import Permission
from voiceagent.tools.builtin.calculate import Calculate
from voiceagent.tools.builtin.create_note import CreateNote
from voiceagent.tools.builtin.get_datetime import GetDatetime
from voiceagent.tools.builtin.git_status import GitStatus
from voiceagent.tools.builtin.search_files import SearchFiles
from voiceagent.tools.registry import Status, ToolRegistry
from voiceagent.tools.sandbox import Workspace


async def calculate(expression):
    call = ToolCall(name="calculate", arguments={"expression": expression})
    return await default_registry().execute(call)


@pytest.mark.parametrize(
    ("expression", "expected", "rounded"),
    [
        ("12*7", "84", False),
        ("0.1 + 0.2", "0.3", False),
        ("2 + 3 * 4", "14", False),
        ("-(2 + 3) * 4", "-20", False),
        ("2^10", "1024", False),
        ("2 ** -1", "0.5", False),
        ("15/100 * 80", "12", False),
        ("1,250,000 ÷ 4", "312500", False),
        ("6 × 7 − 2", "40", False),
        ("sqrt(144)", "12", False),
        ("123456789 * 987654321", "121932631112635269", False),
        ("10 / 4", "2.5", False),
        ("10 / 3", "3.33333333333", True),
        ("5 - 5", "0", False),
        ("100 * 10", "1000", False),
    ],
)
async def test_calculate(expression, expected, rounded):
    result = await calculate(expression)
    assert result.output == {"result": expected, "rounded": rounded}


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('ls')",
        "().__class__",
        "open('/etc/passwd')",
        "[1, 2]",
        "'a' * 5",
        "True + 1",
        "2j * 2",
        "x + 1",
        "sqrt(4, 2)",
        "1 if 1 else 2",
        "lambda: 1",
        "3 +",
        "12,5 + 1",
        "100 + 10% + 5",
        "1 / 0",
        "0 ** 0",
        "sqrt(-1)",
        "(-8) ** 0.5",
        "9 ** 9 ** 9",
        "1e999",
        "9" * 200,
        "(" * 100 + "1" + ")" * 99,
        " ",
    ],
)
async def test_calculate_refuses(expression):
    result = await calculate(expression)
    assert result.status is Status.FAILED
    assert "internal error" not in result.error


@pytest.mark.parametrize("arguments", [{}, {"expression": ""}, {"expression": "1" * 201}, {"x": 1}])
async def test_calculate_invalid_arguments(arguments):
    result = await default_registry().execute(ToolCall(name="calculate", arguments=arguments))
    assert result.status is Status.INVALID_ARGUMENTS


async def test_get_datetime():
    now = datetime(2026, 3, 4, 9, 5, tzinfo=timezone(timedelta(hours=1), "CET"))
    registry = ToolRegistry([GetDatetime(now=lambda: now)])
    result = await registry.execute(ToolCall(name="get_datetime", arguments={}))
    assert result.output == {
        "weekday": "Wednesday",
        "date": "4 March 2026",
        "time": "09:05",
        "timezone": "CET",
    }


async def test_get_datetime_uses_the_real_clock():
    result = await default_registry().execute(ToolCall(name="get_datetime", arguments={}))
    assert str(datetime.now().year) in result.output["date"]


async def test_get_datetime_invalid_arguments():
    call = ToolCall(name="get_datetime", arguments={"city": "Tokyo"})
    assert (await default_registry().execute(call)).status is Status.INVALID_ARGUMENTS


CALLS = [
    ("calculate", {"expression": "1+1"}),
    ("create_note", {"text": "Buy milk"}),
    ("get_datetime", {}),
    ("git_status", {}),
    ("search_files", {"query": "hello"}),
]


def build(name, root):
    workspace = Workspace(root)
    return {
        "calculate": Calculate,
        "create_note": lambda: CreateNote(NoteStore(root / "notes.db")),
        "get_datetime": GetDatetime,
        "git_status": lambda: GitStatus(workspace),
        "search_files": lambda: SearchFiles(workspace),
    }[name]()


def test_every_tool_is_covered_below():
    names = [schema["function"]["name"] for schema in default_registry().schemas()]
    assert names == [name for name, _ in CALLS]


@pytest.mark.parametrize(("name", "arguments"), CALLS)
async def test_timeout(name, arguments, monkeypatch, tmp_path):
    release = threading.Event()
    tool = build(name, tmp_path)
    monkeypatch.setattr(type(tool), "run", lambda self, args: release.wait(10))
    monkeypatch.setattr(type(tool), "timeout_s", 0.05)

    async def approve(tool, args):
        return True

    call = ToolCall(name=name, arguments=arguments)
    result = await ToolRegistry([tool]).execute(call, approve)
    release.set()
    assert result.status is Status.TIMEOUT


@pytest.mark.parametrize(("name", "arguments"), CALLS)
async def test_permission_denial(name, arguments, monkeypatch, tmp_path):
    tool = build(name, tmp_path)
    guarded = name == "create_note"
    assert tool.permission is (Permission.APPROVAL_REQUIRED if guarded else Permission.SAFE)
    monkeypatch.setattr(type(tool), "permission", Permission.APPROVAL_REQUIRED)
    result = await ToolRegistry([tool]).execute(ToolCall(name=name, arguments=arguments))
    assert result.status is Status.PERMISSION_DENIED

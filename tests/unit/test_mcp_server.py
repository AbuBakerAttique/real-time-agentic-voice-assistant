"""Our tools as seen by another program: a real MCP client and a real server process."""

import json
import sys

import pytest
from mcp import Client, StdioServerParameters
from test_file_tools import SECRET, project  # noqa: F401 (fixture)

from voiceagent.mcp.server import build_server
from voiceagent.tools import full_registry

SAFE = {
    "calculate", "get_datetime", "git_diff", "git_log", "git_status", "read_file", "search_files",
}  # fmt: skip


async def call(client, name, **arguments):
    result = await client.call_tool(name, arguments)
    return result.is_error, json.loads(result.content[0].text)


async def test_external_client_can_use_the_server_program(project):  # noqa: F811
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "voiceagent.mcp.server", "--root", str(project)]
    )
    async with Client(server) as client:
        assert {tool.name for tool in (await client.list_tools()).tools} == SAFE
        failed, data = await call(client, "read_file", path="notes.md", start_line=2)
    assert not failed
    assert data["output"]["text"] == "The loudness gate is here\n"


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("edit_file", {"path": "notes.md", "old_text": "gate is", "new_text": "gate was"}),
        ("create_note", {"text": "hello"}),
        ("read_file", {"path": "../outside.txt"}),
        ("read_file", {"path": ".env"}),
        ("read_file", {"path": "notes.md", "approved": True}),
        ("run_shell", {"command": "ls"}),
    ],
)
async def test_client_cannot_write_or_read_private_files(project, name, arguments):  # noqa: F811
    (project / ".env").write_text(SECRET)
    before = (project / "notes.md").read_text()
    database = project.parent / "notes.db"
    async with Client(build_server(full_registry(project, database))) as client:
        failed, data = await call(client, name, **arguments)
    assert failed
    assert SECRET not in str(data)
    assert (project / "notes.md").read_text() == before
    assert not database.exists()

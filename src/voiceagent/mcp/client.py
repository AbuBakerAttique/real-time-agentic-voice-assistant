"""Use tools of other programs through MCP.

Set VOICEAGENT_MCP_SERVERS to a JSON file in the usual format:

    {"mcpServers": {"files": {"command": "some-program", "args": ["--option"]}}}

These programs are started on this computer with the rights of the user, so only list ones you
trust. Their tools are still treated as untrusted: each call needs a yes, whatever the program
says about itself, and their names, descriptions and results are limited and cleaned.
"""

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import jsonschema
from mcp import Client, StdioServerParameters
from pydantic import BaseModel, RootModel
from referencing import Registry

from voiceagent.tools.base import Permission, Tool, ToolError
from voiceagent.tools.text import visible

logger = logging.getLogger(__name__)

NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")
START_TIMEOUT_S = 10.0
MAX_TOOLS = 10  # per program; each one costs room in the prompt
MAX_SCHEMA_CHARS = 4_000
MAX_DESCRIPTION_CHARS = 300
MAX_RESULT_CHARS = 6_000


class ExternalInput(RootModel[dict]):
    """Any arguments. They are checked against the schema of the other program instead."""


class ExternalOutput(BaseModel):
    text: str


class ExternalTool(Tool):
    """One tool of another program."""

    Input = ExternalInput
    Output = ExternalOutput
    permission = Permission.APPROVAL_REQUIRED
    timeout_s = 30.0

    def __init__(self, server: str, client: Client, remote, loop: asyncio.AbstractEventLoop):
        self.name = f"{server}_{remote.name}"
        self.description = _clean(remote.description or remote.name)[:MAX_DESCRIPTION_CHARS]
        self._server = server
        self._client = client
        self._remote_name = remote.name
        self._schema = remote.input_schema
        self._loop = loop

    def schema(self) -> dict:
        # "<" could close the block of the prompt in which the tools are listed.
        parameters = json.loads(_clean(json.dumps(self._schema)))
        function = {"name": self.name, "description": self.description, "parameters": parameters}
        return {"type": "function", "function": function}

    def check(self, args: ExternalInput) -> None:
        try:
            # The empty registry means that a schema cannot make us load something from the web.
            jsonschema.Draft202012Validator(self._schema, registry=Registry()).validate(args.root)
        except jsonschema.ValidationError as err:
            raise ToolError(f"Invalid arguments: {err.message[:200]}") from None
        except Exception:
            raise ToolError("The arguments could not be checked.") from None

    def approval_question(self, args: ExternalInput) -> str:
        return (
            f"Use {self._remote_name} of the program {self._server}? "
            "What it gets is on your screen. Yes or no?"
        )

    def approval_details(self, args: ExternalInput) -> str:
        arguments = json.dumps(args.root, indent=2, ensure_ascii=False)
        return visible(f"{self._server}: {self._remote_name}\n{arguments}")

    def run(self, args: ExternalInput) -> ExternalOutput:
        # Tools run on their own thread, but the connection belongs to the event loop.
        call = asyncio.run_coroutine_threadsafe(
            self._client.call_tool(
                self._remote_name, args.root, read_timeout_seconds=self.timeout_s - 2
            ),
            self._loop,
        )
        try:
            result = call.result(timeout=self.timeout_s - 1)
        except Exception:
            call.cancel()
            raise ToolError(f"The program {self._server} did not answer.") from None
        text = "\n".join(part.text for part in result.content if part.type == "text")
        if result.is_error:
            raise ToolError(f"The program reported an error: {text[:500]}")
        return ExternalOutput(text=text[:MAX_RESULT_CHARS])


@asynccontextmanager
async def external_tools(config: Path | None) -> AsyncIterator[list[Tool]]:
    """Start the listed programs and stop them at the end. One that fails is left out."""
    async with AsyncExitStack() as stack:
        tools: list[Tool] = []
        for name, server in _read(config).items():
            try:
                async with asyncio.timeout(START_TIMEOUT_S):
                    client = await stack.enter_async_context(Client(server))
                    remote = (await client.list_tools()).tools
            except Exception:
                logger.exception("The MCP program %s could not be started", name)
                continue
            tools += wrap(name, client, remote)
        yield tools


def wrap(server: str, client: Client, remote: list) -> list[Tool]:
    """Keep the usable tools. Must be called on the event loop that owns the client."""
    tools, seen = [], set()
    for tool in remote:
        usable = NAME.fullmatch(tool.name) and tool.name not in seen
        if not usable or len(json.dumps(tool.input_schema)) > MAX_SCHEMA_CHARS:
            logger.warning("A tool of the MCP program %s was left out", server)
            continue
        seen.add(tool.name)
        tools.append(ExternalTool(server, client, tool, asyncio.get_running_loop()))
    if len(tools) > MAX_TOOLS:
        logger.warning("Only the first %d tools of %s are used", MAX_TOOLS, server)
    return tools[:MAX_TOOLS]


def _read(config: Path | None) -> dict[str, StdioServerParameters]:
    if config is None:
        return {}
    servers = json.loads(config.read_text(encoding="utf-8"))["mcpServers"]
    for name in servers:
        if not NAME.fullmatch(name):
            raise ValueError(f"Not a usable name for an MCP program: {name!r}")
    return {name: StdioServerParameters(**server) for name, server in servers.items()}


def _clean(text: str) -> str:
    return visible(text.replace("<", " ").replace(">", " "))

"""Checks and runs the tool calls that the LLM proposes.

The LLM's output is only a request. Everything that decides whether it happens is here, in code:
known tool, allowed, valid arguments, approved by the user, finished in time.
"""

import asyncio
import json
import logging
import threading
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ValidationError

from voiceagent.llm.tool_calls import ToolCall
from voiceagent.tools.base import Permission, Tool, ToolError

logger = logging.getLogger(__name__)

MAX_OUTPUT_CHARS = 8_000  # about 2,000 tokens, so one result cannot flood the context

# Gets the tool and its validated arguments, returns True only if the user said yes.
Approver = Callable[[Tool, BaseModel], Awaitable[bool]]


@dataclass(frozen=True)
class ApprovalRequest:
    question: str  # short enough to be spoken
    details: str | None = None  # must be shown on a screen, for example a diff


class Status(StrEnum):
    OK = "ok"
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    PERMISSION_DENIED = "permission_denied"
    TIMEOUT = "timeout"
    FAILED = "failed"


class ToolResult(BaseModel):
    tool: str
    status: Status
    output: dict | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is Status.OK

    def for_llm(self) -> str:
        """JSON text for the `tool` message.

        "<" and ">" are escaped so that text inside a file or note cannot close the
        <tool_response> block and pose as a message from the user or the system.
        """
        data = self.model_dump(mode="json", exclude_none=True, exclude={"tool"})
        text = json.dumps(data, ensure_ascii=False)
        return text.replace("<", "\\u003c").replace(">", "\\u003e")


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = ()):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool name used twice: {tool.name}")
        self._tools[tool.name] = tool

    def only(self, permission: Permission) -> "ToolRegistry":
        """A registry with just the tools of one permission level."""
        return ToolRegistry(t for t in self._tools.values() if t.permission is permission)

    def schemas(self) -> list[dict]:
        """Tools for the LLM's prompt, always in the same order so the prompt cache stays valid."""
        return [
            self._tools[name].schema()
            for name in sorted(self._tools)
            if self._tools[name].permission is not Permission.FORBIDDEN
        ]

    def permissions(self) -> dict[str, Permission]:
        return {name: self._tools[name].permission for name in sorted(self._tools)}

    def validate(self, name: str, arguments: dict) -> BaseModel:
        """Check arguments without running the tool. Raises KeyError or ValidationError."""
        return self._tools[name].Input.model_validate(arguments)

    def approval_request(self, call: ToolCall) -> ApprovalRequest | None:
        """What to ask the user, or None if this call needs no yes or will fail anyway."""
        tool = self._tools.get(call.name)
        if tool is None or tool.permission is not Permission.APPROVAL_REQUIRED:
            return None
        try:
            args = tool.Input.model_validate(call.arguments)
            tool.check(args)
            return ApprovalRequest(tool.approval_question(args), tool.approval_details(args))
        except (ValidationError, ToolError):
            return None

    async def execute(self, call: ToolCall, approve: Approver | None = None) -> ToolResult:
        """Run one call. Never raises for a bad call or a broken tool: the LLM gets the error."""
        result = await self._execute(call, approve)
        # Arguments and outputs can be personal, so only the outcome is logged.
        logger.info("Tool %r: %s", call.name[:60], result.status)
        return result

    async def _execute(self, call: ToolCall, approve: Approver | None) -> ToolResult:
        def failure(status: Status, error: str) -> ToolResult:
            return ToolResult(tool=call.name, status=status, error=error)

        tool = self._tools.get(call.name)
        if tool is None:
            known = ", ".join(s["function"]["name"] for s in self.schemas())
            return failure(Status.UNKNOWN_TOOL, f"No such tool. Available tools: {known}")

        if tool.permission is Permission.FORBIDDEN:
            return failure(Status.PERMISSION_DENIED, "This tool is not allowed.")

        try:
            args = tool.Input.model_validate(call.arguments)
        except ValidationError as err:
            return failure(Status.INVALID_ARGUMENTS, _explain(err))

        try:
            tool.check(args)
        except ToolError as err:
            return failure(Status.FAILED, str(err))
        except Exception:
            logger.exception("Tool %s crashed in its check", tool.name)
            return failure(Status.FAILED, "The tool failed because of an internal error.")

        # Anything that is not explicitly safe needs a yes. No approver means no.
        if tool.permission is not Permission.SAFE and (
            approve is None or await approve(tool, args) is not True
        ):
            return failure(Status.PERMISSION_DENIED, "The user did not approve this action.")

        try:
            async with asyncio.timeout(tool.timeout_s) as limit:
                output = await _run_in_thread(tool, args)
        except ToolError as err:
            return failure(Status.FAILED, str(err))
        except Exception as err:
            if isinstance(err, TimeoutError) and limit.expired():
                return failure(Status.TIMEOUT, f"Stopped after {tool.timeout_s:g} seconds.")
            # Details go to the log only. They may contain paths or other private data.
            logger.exception("Tool %s crashed", tool.name)
            return failure(Status.FAILED, "The tool failed because of an internal error.")

        if len(output.model_dump_json()) > MAX_OUTPUT_CHARS:
            return failure(Status.FAILED, "The result is too long. Ask for something narrower.")
        return ToolResult(tool=call.name, status=Status.OK, output=output.model_dump(mode="json"))


def _explain(err: ValidationError) -> str:
    """Short text the LLM can use to correct its call."""
    problems = []
    for item in err.errors()[:5]:
        where = ".".join(str(part) for part in item["loc"]) or "arguments"
        problems.append(f"{where}: {item['msg']}")
    return "; ".join(problems)


async def _run_in_thread(tool: Tool, args: BaseModel) -> BaseModel:
    """Run the tool on a new daemon thread.

    A shared thread pool would be simpler, but a hung tool would keep one of its threads for
    good and block the program from exiting.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future = loop.create_future()

    def finish(output: BaseModel | None, error: Exception | None) -> None:
        if future.done():  # timed out or cancelled, nobody is waiting any more
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(output)

    def work() -> None:
        output, error = None, None
        try:
            output = tool.run(args)
            if not isinstance(output, tool.Output):
                raise TypeError(f"{tool.name} returned {type(output).__name__}")
        except Exception as err:
            output, error = None, err
        try:
            loop.call_soon_threadsafe(finish, output, error)
        except RuntimeError:
            logger.debug("Tool %s finished after the event loop closed", tool.name)

    threading.Thread(target=work, name=f"tool-{tool.name}", daemon=True).start()
    return await future

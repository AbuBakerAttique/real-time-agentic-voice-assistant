"""The agent loop: think -> run a tool -> think again, until there is an answer.

`fallback_call` may name a tool for the case that the LLM wants to answer at once without any, for
example a document search. The LLM is then stopped at its first word, the tool runs, and the LLM
answers with its result. If the LLM chooses a tool itself, the fallback is not used.

    think --no tool call--> END
      |
      +--tool call--> needs a yes? --yes--> ask --> run
                           |                         |
                           +--no-----------> run ----+--> next call, or think again

LangGraph runs these steps. It can stop inside `ask`, hand the question to whoever runs the
graph (terminal, voice, later the web page) and continue with the answer. The safety checks are
not here: the registry checks every call again when it runs, whatever the graph decided.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import asdict
from typing import TypedDict
from uuid import uuid4

import langsmith
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from voiceagent.core.workers import stream_mlx
from voiceagent.llm.tool_calls import ToolCall, ToolCallFilter, parse_tool_calls
from voiceagent.tools.base import ToolError
from voiceagent.tools.registry import Status, ToolRegistry, ToolResult

# LangGraph brings LangSmith along, which can upload every prompt to a server. This switch wins
# over all environment variables.
langsmith.configure(enabled=False)

logger = logging.getLogger(__name__)

MAX_TOOL_STEPS = 5
NO_ANSWER = "Sorry, I could not finish that."

# Gets the question, returns True only if the user clearly said yes.
Ask = Callable[[str], Awaitable[bool]]


class AgentState(TypedDict):
    """Plain data only, because LangGraph stores it when it pauses."""

    messages: list[dict]
    calls: list[dict]  # still to run
    fallback: dict | None  # tool call to make if the LLM starts without one
    steps: int  # tool steps used in this turn
    approved: bool  # the user's answer for the next call
    shown: str | None  # the details the user saw when they answered
    refused: bool  # the user said no in this turn
    spoke: bool  # some text has already been sent to the user
    done: bool


class Agent:
    def __init__(
        self,
        llm,
        registry: ToolRegistry,
        on_tool: Callable[[ToolCall, ToolResult], None] | None = None,
        on_details: Callable[[str], None] | None = None,
        fallback_call: Callable[[str], ToolCall | None] | None = None,  # gets the user's text
    ):
        """`on_details` shows what is too long to say aloud, such as a diff, before the user is
        asked. Without it, calls that need it are refused: nobody can approve what they did not
        see."""
        self.llm = llm
        self.registry = registry
        self.tools = registry.schemas()
        self.turn_messages: list[dict] = []  # what the last finished turn added
        self.tool_messages: list[dict] = []  # finished tool calls, also of an unfinished turn
        self._turn_start = 0
        self._on_tool = on_tool or (lambda call, result: None)
        self._on_details = on_details
        self._fallback_call = fallback_call
        self._memory = InMemorySaver()  # holds a paused turn; emptied after each turn
        graph = StateGraph(AgentState)
        graph.add_node("think", self._think)
        graph.add_node("ask", self._ask_user)
        graph.add_node("run", self._run)
        graph.add_edge(START, "think")
        graph.add_conditional_edges("think", self._next, ["think", "ask", "run", END])
        graph.add_edge("ask", "run")
        graph.add_conditional_edges("run", self._next, ["think", "ask", "run", END])
        self._graph = graph.compile(checkpointer=self._memory)

    async def reply(self, messages: list[dict], ask: Ask | None = None) -> AsyncIterator[str]:
        """Yield the text for the user as it is written. Tool calls are not part of it.

        `ask` puts a question to the user. Without it, every guarded tool is refused.

        Afterwards `turn_messages` holds everything the turn added, for the history.
        """
        self.turn_messages, self.tool_messages = [], []
        self._turn_start = len(messages)
        thread = uuid4().hex
        # Our own step limit ends the loop. This one only guards against a bug in the graph.
        config = {"configurable": {"thread_id": thread}, "recursion_limit": 50}
        graph_input = AgentState(
            messages=messages,
            calls=[],
            fallback=await self._choose_fallback(messages),
            steps=0,
            approved=False,
            shown=None,
            refused=False,
            spoke=False,
            done=False,
        )
        try:
            while graph_input is not None:
                request = None
                events = self._graph.astream(graph_input, config, stream_mode=["custom", "updates"])
                async with aclosing(events):
                    async for mode, data in events:
                        if mode == "custom":
                            yield data
                        elif "__interrupt__" in data:
                            request = data["__interrupt__"][0].value
                graph_input = None
                if request is not None:
                    approved = await self._get_approval(request, ask)
                    answer = {"approved": approved, "shown": request["details"]}
                    graph_input = Command(resume=answer)
            final = await self._graph.aget_state(config)
            self.turn_messages = final.values["messages"][len(messages) :]
        finally:
            self._memory.delete_thread(thread)

    async def _choose_fallback(self, messages: list[dict]) -> dict | None:
        if self._fallback_call is None or messages[-1]["role"] != "user":
            return None
        try:
            call = await asyncio.to_thread(self._fallback_call, messages[-1]["content"])
        except Exception:
            logger.exception("Choosing a fallback tool failed")
            return None
        return call.model_dump() if call else None

    async def _get_approval(self, request: dict, ask: Ask | None) -> bool:
        if ask is None:
            return False
        if request["details"] is not None:
            if self._on_details is None:
                return False
            self._on_details(request["details"])
        return await ask(request["question"]) is True

    # --- Steps ---

    async def _think(self, state: AgentState) -> dict:
        """One LLM call. Its text goes to the user at once, its tool calls do not."""
        write = get_stream_writer()
        visible = ToolCallFilter()
        spoke, started = state["spoke"], False
        raw = []
        fallback = state["fallback"]

        def show(text: str) -> None:
            nonlocal spoke, started
            if not started:
                text = text.lstrip()
            if not text:
                return
            if spoke and not started:
                text = " " + text  # "Let me check." and the answer come from two LLM calls
            spoke = started = True
            write(text)

        tokens = stream_mlx(lambda: self.llm.stream(state["messages"], tools=self.tools))
        async with aclosing(tokens):
            async for piece in tokens:
                raw.append(piece)
                text = visible.push(piece)
                if fallback and text.strip():
                    break  # it answers without a tool; nothing has been shown yet
                show(text)
            else:
                text = visible.flush()
                if not (fallback and text.strip()):
                    show(text)
                    fallback = None
        if fallback:
            message = {"role": "assistant", "content": "", "tool_calls": [fallback]}
            messages = [*state["messages"], message]
            return {"messages": messages, "calls": [fallback], "fallback": None}

        text = "".join(raw)
        calls = [call.model_dump() for call in parse_tool_calls(text)]
        steps = state["steps"]
        finished = steps >= MAX_TOOL_STEPS or not visible.found_call
        if finished:
            answer = text.partition(ToolCallFilter.TAG)[0].strip()
            if not spoke:
                answer = NO_ANSWER
                write(answer)
            message = {"role": "assistant", "content": answer}
            return {"messages": [*state["messages"], message], "done": True}
        if calls:
            message = {
                "role": "assistant",
                "content": text.partition(ToolCallFilter.TAG)[0].strip(),
                "tool_calls": calls,
            }
            return {
                "messages": [*state["messages"], message],
                "calls": calls,
                "spoke": spoke,
                "fallback": None,
            }
        # Broken JSON. Tell the LLM and let it try again; this costs one step.
        error = ToolResult(
            tool="", status=Status.INVALID_ARGUMENTS, error="The tool call is not valid JSON."
        )
        messages = [
            *state["messages"],
            {"role": "assistant", "content": text.strip()},
            {"role": "tool", "content": error.for_llm()},
        ]
        return {"messages": messages, "steps": steps + 1, "spoke": spoke, "fallback": None}

    def _next(self, state: AgentState) -> str:
        if state["done"]:
            return END
        if not state["calls"]:
            return "think"
        # After a no, do not keep asking: the registry refuses the call without approval.
        if state["steps"] < MAX_TOOL_STEPS and not state["refused"] and self._request(state):
            return "ask"
        return "run"

    def _request(self, state: AgentState) -> dict | None:
        request = self.registry.approval_request(ToolCall(**state["calls"][0]))
        return asdict(request) if request else None

    def _ask_user(self, state: AgentState) -> dict:
        """Pause for the user. LangGraph runs this step again from its first line after the
        answer, so it must do nothing but ask."""
        answer = interrupt(self._request(state))
        approved = answer["approved"] is True
        return {"approved": approved, "shown": answer["shown"], "refused": not approved}

    async def _run(self, state: AgentState) -> dict:
        call = ToolCall(**state["calls"][0])
        if state["steps"] >= MAX_TOOL_STEPS:
            result = ToolResult(
                tool=call.name,
                status=Status.FAILED,
                error="Tool limit reached. Answer with what you already know.",
            )
        else:

            async def approve(tool, args) -> bool:
                if not state["approved"]:
                    return False
                # The file may have changed while the user was thinking. The yes was for what
                # they saw, so anything else needs a new question.
                try:
                    return tool.approval_details(args) == state["shown"]
                except ToolError:
                    return False

            result = await self.registry.execute(call, approve)
        self._on_tool(call, result)
        messages = [*state["messages"], {"role": "tool", "content": result.for_llm()}]
        if not state["calls"][1:]:  # every call has its result, so this is a valid history
            self.tool_messages = messages[self._turn_start :]
        return {
            "messages": messages,
            "calls": state["calls"][1:],
            "steps": state["steps"] + 1,
            "approved": False,  # a yes is for one call only
            "shown": None,
        }

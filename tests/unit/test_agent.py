"""The agent loop with a scripted LLM and real tools."""

import asyncio
import json
import os
import subprocess
import sys
import threading
from contextlib import aclosing
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from voiceagent.agent.graph import MAX_TOOL_STEPS, NO_ANSWER, Agent
from voiceagent.llm.conversation import Conversation
from voiceagent.memory.notes import NoteStore
from voiceagent.pipeline.responder import stream_reply
from voiceagent.tools import default_registry


def tool_call(name, **arguments):
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


SUM = tool_call("calculate", expression="381*47")
NOTE = tool_call("create_note", text="Call Sam")


class ScriptedLLM:
    """Gives one prepared reply per call, the last one again if asked more often."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def stream(self, messages, tools=None):
        self.prompts.append(messages)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        for start in range(0, len(reply), 4):  # tags arrive in fragments
            yield reply[start : start + 4]


class Setup:
    def __init__(self, tmp_path, *replies, answer=True):
        self.llm = ScriptedLLM(*replies)
        self.questions = []
        self.answer = answer
        self.results = []
        self.notes = NoteStore(tmp_path / "notes.db")

        self.agent = Agent(
            self.llm,
            default_registry(database=tmp_path / "notes.db"),
            on_tool=lambda call, result: self.results.append((call.name, str(result.status))),
        )

    async def ask(self, question):
        self.questions.append(question)
        return self.answer

    async def say(self, text="question"):
        messages = [{"role": "user", "content": text}]
        return "".join([piece async for piece in self.agent.reply(messages, self.ask)])


async def test_direct_answer_uses_no_tool(tmp_path):
    setup = Setup(tmp_path, "Otters hold hands.")
    assert await setup.say() == "Otters hold hands."
    assert setup.results == []


async def test_tool_result_goes_back_to_the_llm(tmp_path):
    setup = Setup(tmp_path, SUM, "It is 17907.")
    assert await setup.say() == "It is 17907."
    assistant, tool = setup.llm.prompts[1][-2:]
    assert assistant["tool_calls"] == [{"name": "calculate", "arguments": {"expression": "381*47"}}]
    assert tool["role"] == "tool" and '"17907"' in tool["content"]


async def test_text_before_a_call_is_kept_and_the_call_is_hidden(tmp_path):
    setup = Setup(tmp_path, f"Let me check.\n{SUM}", "\nIt is 17907.")
    assert await setup.say() == "Let me check.\n It is 17907."


async def test_several_calls_in_one_reply_run_in_order(tmp_path):
    setup = Setup(tmp_path, f"{SUM}\n{NOTE}\n{tool_call('get_datetime')}", "Done.")
    assert await setup.say() == "Done."
    assert [name for name, _ in setup.results] == ["calculate", "create_note", "get_datetime"]


async def test_note_is_saved_once_after_a_yes(tmp_path):
    setup = Setup(tmp_path, NOTE, "Saved.")
    assert await setup.say() == "Saved."
    assert setup.questions == ['Save this note? "Call Sam" Yes or no?']
    assert setup.notes.all() == [(1, "Call Sam")]


@pytest.mark.parametrize("answer", [False, None, "yes"])
async def test_no_note_without_a_clear_yes(tmp_path, answer):
    setup = Setup(tmp_path, NOTE, "Not saved.", answer=answer)
    await setup.say()
    assert setup.results == [("create_note", "permission_denied")]
    assert setup.notes.all() == []


async def test_no_note_when_nobody_can_be_asked(tmp_path):
    setup = Setup(tmp_path, NOTE, "Not saved.")
    assert [piece async for piece in setup.agent.reply([])]
    assert setup.notes.all() == []


async def test_a_yes_counts_for_one_call_only(tmp_path):
    setup = Setup(tmp_path, f"{NOTE}{tool_call('create_note', text='Other')}", "Done.")
    await setup.say()
    assert len(setup.questions) == 2


async def test_after_a_no_the_user_is_not_asked_again(tmp_path):
    setup = Setup(tmp_path, NOTE, NOTE, NOTE, "Fine.", answer=False)
    assert await setup.say() == "Fine."
    assert len(setup.questions) == 1
    assert setup.notes.all() == []


async def test_a_no_does_not_carry_over_to_the_next_turn(tmp_path):
    setup = Setup(tmp_path, NOTE, "Fine.", NOTE, "Fine.", answer=False)
    await setup.say()
    await setup.say()
    assert len(setup.questions) == 2


@pytest.mark.parametrize("calls", [1, 3])
async def test_endless_tool_calls_stop_at_the_limit(tmp_path, calls):
    setup = Setup(tmp_path, SUM * calls)
    assert await setup.say() == NO_ANSWER
    assert [status for _, status in setup.results].count("ok") == MAX_TOOL_STEPS
    assert len(setup.llm.prompts) <= MAX_TOOL_STEPS + 1


async def test_broken_call_is_returned_for_a_retry(tmp_path):
    setup = Setup(tmp_path, "<tool_call>{broken</tool_call>", SUM, "It is 17907.")
    assert await setup.say() == "It is 17907."
    assert "not valid JSON" in setup.llm.prompts[1][-1]["content"]


async def test_endless_broken_calls_stop(tmp_path):
    assert await Setup(tmp_path, "<tool_call>{broken").say() == NO_ANSWER


async def test_llm_failure_reaches_the_caller_and_the_next_turn_works(tmp_path):
    setup = Setup(tmp_path, "Hello.")
    stream = setup.llm.stream

    def fail(messages, tools=None):
        raise RuntimeError("out of memory")

    setup.llm.stream = fail
    with pytest.raises(RuntimeError, match="out of memory"):
        await setup.say()
    setup.llm.stream = stream
    assert await setup.say() == "Hello."


async def test_text_arrives_while_the_llm_is_still_writing(tmp_path):
    setup = Setup(tmp_path, "x")
    more = threading.Event()

    def stream(messages, tools=None):
        yield "First."
        assert more.wait(5), "the first piece was held back"
        yield " Second."

    setup.llm.stream = stream
    pieces = []
    async with asyncio.timeout(5):
        async for piece in setup.agent.reply([]):
            pieces.append(piece)
            more.set()
    assert pieces == ["First.", " Second."]


async def test_stopping_early_stops_the_llm_and_keeps_nothing(tmp_path):
    setup = Setup(tmp_path, "x")
    closed = threading.Event()

    def stream(messages, tools=None):
        try:
            while True:
                yield "word "
        finally:
            closed.set()

    setup.llm.stream = stream
    async with aclosing(setup.agent.reply([])) as pieces:
        async for _ in pieces:
            break
    assert closed.is_set()
    assert not setup.agent._memory.storage


async def test_nothing_of_a_finished_turn_stays_in_the_checkpointer(tmp_path):
    setup = Setup(tmp_path, NOTE, "Saved.")
    await setup.say()
    assert not setup.agent._memory.storage
    assert not setup.agent._memory.writes


async def test_history_keeps_tool_calls_and_results(tmp_path):
    setup = Setup(tmp_path, f"One moment.{SUM}", "It is 17907.")
    conversation = Conversation("system")
    async for _ in stream_reply(setup.agent, conversation, "381 times 47?"):
        pass
    assert conversation.turns == [("381 times 47?", "One moment. It is 17907.")]
    history = conversation.messages_for("And now?")
    assert [m["role"] for m in history] == [
        "system", "user", "assistant", "tool", "assistant", "user",
    ]  # fmt: skip
    assert history[2]["tool_calls"][0]["name"] == "calculate"
    assert history[4] == {"role": "assistant", "content": "It is 17907."}


# --- Nothing is uploaded ---

TRACED_RUN = """
import asyncio, sys
from langgraph.graph import END, START, StateGraph
from langchain_core.tracers.langchain import wait_for_all_tracers
if sys.argv[1] == "ours":
    import voiceagent.agent.graph
graph = StateGraph(dict)
graph.add_node("step", lambda state: state)
graph.add_edge(START, "step")
graph.add_edge("step", END)
graph.compile().invoke({"secret": "private words"})
wait_for_all_tracers()
from langsmith.run_trees import get_cached_client
if sys.argv[1] != "ours":
    get_cached_client().flush()
"""


@pytest.mark.parametrize(("mode", "expected"), [("plain", True), ("ours", False)])
def test_langsmith_never_sends_anything(mode, expected):
    """Tracing is switched on in the environment. Plain LangGraph uploads, our agent does not."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = os.environ | {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_TRACING_V2": "true",
        "LANGCHAIN_TRACING_V2": "true",
        "LANGSMITH_API_KEY": "not-a-real-key",
        "LANGSMITH_ENDPOINT": f"http://127.0.0.1:{server.server_port}",
    }
    try:
        subprocess.run([sys.executable, "-c", TRACED_RUN, mode], env=env, check=True, timeout=60)
    finally:
        server.shutdown()
    assert bool(requests) is expected

"""The browser version with a real web server, fake models and a fake browser."""

import asyncio
import contextlib
import json

import numpy as np
import pytest
import uvicorn
import websockets
from test_agent import ScriptedLLM
from test_assistant import FakeSTT, FakeTTS
from test_voice_approval import LevelVAD

from voiceagent.agent.graph import Agent
from voiceagent.api.audio import BrowserSpeaker
from voiceagent.api.server import create_app
from voiceagent.llm.conversation import Conversation
from voiceagent.pipeline.assistant import VoiceAssistant
from voiceagent.tools import default_registry
from voiceagent.vad.endpointer import Endpointer

SPEECH = np.full(512, 20_000, dtype="<i2").tobytes()
SILENCE = bytes(1024)


class Server:
    pages = ()

    def __init__(self, heard, replies):
        self.llm = ScriptedLLM(*replies)
        self.stt = FakeSTT(heard)
        self.assistants = []

    def make_assistant(self, speaker, send):
        send({"type": "hello", "rate": 24_000})
        self.assistants.append(
            VoiceAssistant(
                self.stt,
                Agent(self.llm, default_registry()),
                FakeTTS(),  # 10 samples for every sentence
                speaker,
                Conversation("system"),
                barge_in_ms=160,
                on_state=lambda state: send({"type": "state", "state": str(state)}),
                on_text=lambda who, text: send({"type": "text", "who": who, "text": text}),
            )
        )
        return self.assistants[-1]

    async def __aenter__(self):
        import socket

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        self.port = listener.getsockname()[1]
        app = create_app(self.port, self.make_assistant, LevelVAD(), Endpointer, self.pages)
        self.server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        self.task = asyncio.create_task(self.server.serve(sockets=[listener]))
        while not self.server.started:  # noqa: ASYNC110
            await asyncio.sleep(0.005)
        return self

    async def __aexit__(self, *error):
        self.server.should_exit = True
        async with asyncio.timeout(10):
            await self.task

    def connect(self, origin=None, path="/ws", **options):
        return websockets.connect(
            f"ws://127.0.0.1:{self.port}{path}",
            origin=origin or f"http://127.0.0.1:{self.port}",
            **options,
        )


class Browser:
    """Plays only when the test says so, like a page whose reports we control."""

    def __init__(self, socket):
        self.socket = socket
        self.messages = []
        self.audio = 0
        self.stops = 0

    async def until(self, condition):
        async with asyncio.timeout(5):
            while not condition():
                message = await self.socket.recv()
                if isinstance(message, bytes):
                    self.audio += len(message) // 2
                else:
                    self.messages.append(json.loads(message))
                    if self.messages[-1]["type"] == "stop":
                        self.stops += 1
                        self.audio = 0

    async def say(self):
        for frame in [SPEECH] * 12 + [SILENCE] * 25:
            await self.socket.send(frame)

    async def played(self, samples):
        report = {"type": "played", "stops": self.stops, "samples": samples}
        await self.socket.send(json.dumps(report))

    def said(self, who):
        return [m["text"] for m in self.messages if m["type"] == "text" and m["who"] == who]

    @property
    def state(self):
        return [m["state"] for m in self.messages if m["type"] == "state"][-1]


async def test_a_turn_ends_when_the_browser_has_played_it():
    async with Server(["hello"], ["One. Two."]) as server, server.connect() as socket:
        browser = Browser(socket)
        await browser.say()
        await browser.until(lambda: browser.audio == 20)
        assert browser.messages[0] == {"type": "hello", "rate": 24_000}
        assert browser.said("you") == ["hello"]
        assert browser.said("assistant") == ["One.", "Two."]
        assert server.assistants[0].turns == [] and browser.state == "speaking"
        await browser.played(20)
        await browser.until(lambda: browser.state == "listening")
        assert server.assistants[0].turns[0].answered


async def test_speaking_stops_the_browser_and_the_history_keeps_what_was_played():
    story = "One two three four five. Six seven. Eight nine."
    async with Server(["tell me", "stop"], [story, "Fine."]) as server, server.connect() as socket:
        browser = Browser(socket)
        await browser.say()
        await browser.until(lambda: browser.audio == 30)
        await browser.played(10)
        await browser.say()
        await browser.until(lambda: browser.stops == 1)
        await browser.until(lambda: browser.audio == 10)
        await browser.played(10)
        await browser.until(lambda: browser.state == "listening")
        history = server.assistants[0].conversation.turns
    assert history == [("tell me", "One two three four five."), ("stop", "Fine.")]


async def test_only_our_own_page_may_connect():
    async with Server([], []) as server:
        for origin in ("http://evil.example", f"https://127.0.0.1:{server.port}", "null"):
            with pytest.raises(websockets.InvalidStatus) as refused:
                async with server.connect(origin=origin):
                    pass
            assert refused.value.response.status_code == 403
        # A website that points its own name at this computer.
        with pytest.raises(websockets.InvalidStatus) as refused:
            async with websockets.connect(
                f"ws://evil.example:{server.port}/ws", host="127.0.0.1", port=server.port
            ):
                pass
        assert refused.value.response.status_code == 400
        assert server.assistants == []


async def test_one_conversation_at_a_time_and_a_new_one_after_leaving():
    async with Server(["again"], ["Hi."]) as server:
        async with server.connect() as first:
            await first.recv()
            async with server.connect() as second:
                with contextlib.suppress(websockets.ConnectionClosed):
                    await second.recv()
                assert second.close_code == 4000 and "already in use" in second.close_reason
            await first.ping()
        async with asyncio.timeout(5):
            while True:  # the server needs a moment to end the first one
                async with server.connect() as third:
                    with contextlib.suppress(websockets.ConnectionClosed):
                        await third.recv()
                        break
        assert len(server.assistants) == 2


async def test_leaving_in_the_middle_of_a_reply_stops_it():
    async with Server(["tell me"], ["One. Two."]) as server:
        async with server.connect() as socket:
            browser = Browser(socket)
            await browser.say()
            await browser.until(lambda: browser.audio == 20)
        async with asyncio.timeout(5):
            while not server.assistants[0].turns:  # noqa: ASYNC110
                await asyncio.sleep(0.005)
        assert server.assistants[0].turns[0].cancelled


@pytest.mark.parametrize("message", [b"short", "no json", '{"type": "other"}', "[]", "x" * 20_000])
async def test_wrong_messages_end_only_that_connection(message):
    async with Server([], []) as server:
        async with server.connect() as socket:
            await socket.recv()
            await socket.send(message)
            async with asyncio.timeout(5):
                await socket.wait_closed()
            assert socket.close_code in (1003, 1009)
        async with asyncio.timeout(5), server.connect() as socket:
            await socket.recv()


async def test_the_page_loads_nothing_from_elsewhere():
    from voiceagent.api.server import FILES, STATIC

    async with Server([], []) as server:
        for path in FILES:
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            writer.write(
                f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".encode()
            )
            answer = (await reader.read()).decode()
            writer.close()
            assert answer.startswith("HTTP/1.1 200") and "default-src 'self'" in answer
    for name, _ in FILES.values():
        text = (STATIC / name).read_text()
        text = text.replace("http://www.w3.org/2000/svg", "")  # a name, nothing is loaded
        assert "http://" not in text and "https://" not in text and "innerHTML =" not in text


def test_reports_from_before_a_stop_do_not_count():
    sent = []
    speaker = BrowserSpeaker(sent.append)
    speaker.play(np.ones(100, dtype=np.float32))
    speaker.report(0, 40)
    speaker.stop()
    speaker.play(np.ones(50, dtype=np.float32))
    speaker.report(0, 70)
    assert speaker.played_samples == 40 and speaker.busy
    speaker.report(1, 999)  # never more than there was
    assert speaker.played_samples == 90 and not speaker.busy

"""Approval by button, and the Memory, Results and Setup views, with the real wiring."""

import json
import urllib.error
import urllib.request
from asyncio import to_thread

import pytest
from test_agent import NOTE, SUM, ScriptedLLM
from test_assistant import FakeSTT, FakeTTS
from test_toolbox import TEA, open_toolbox, place  # noqa: F401 (place is a fixture)
from test_voice_approval import LevelVAD
from test_web import Browser, Server

from voiceagent.__main__ import Parts, browser_assistant, summarise
from voiceagent.api.pages import pages
from voiceagent.api.results import SPEED, TESTS, load_results
from voiceagent.core.settings import Settings
from voiceagent.memory.notes import NoteStore
from voiceagent.pipeline.assistant import TurnRecord


class App(Server):
    """The server as `voiceagent --web` builds it, with fake models."""

    def __init__(self, toolbox, heard=(), replies=("Hi.",)):
        tts = FakeTTS()
        tts.sample_rate = 24_000
        vad = LevelVAD()
        vad.frame_size = 512
        settings = Settings(all_tools=toolbox.keeps_history)
        self.assistants = []
        self.parts = Parts(settings, toolbox, FakeSTT(heard), ScriptedLLM(*replies), tts, vad)
        self.pages = pages(toolbox, self.parts.setup())

    def make_assistant(self, speaker, send):
        self.assistants.append(browser_assistant(self.parts, speaker, send))
        return self.assistants[-1]

    async def request(self, path, method="GET", origin=None):
        url = f"http://127.0.0.1:{self.port}{path}"
        headers = {"Origin": origin} if origin else {}

        def send():
            request = urllib.request.Request(url, method=method, headers=headers)
            try:
                with urllib.request.urlopen(request) as answer:
                    return answer.status, json.load(answer)
            except urllib.error.HTTPError as error:
                return error.code, None

        return await to_thread(send)

    async def delete(self, path):
        return (await self.request(path, "DELETE", f"http://127.0.0.1:{self.port}"))[0]


class Clicker(Browser):
    """Plays everything at once."""

    async def until(self, condition):
        async def play():
            if self.audio:
                await self.played(self.audio)

        while not condition():
            seen = len(self.messages), self.audio
            await super().until(lambda seen=seen: (len(self.messages), self.audio) != seen)
            await play()

    def all(self, kind):
        return [message for message in self.messages if message["type"] == kind]

    async def click(self, number, yes):
        message = {"type": "answer", "number": number, "yes": yes}
        await self.socket.send(json.dumps(message))

    def finished(self):
        return bool(self.all("turn")) and self.state == "listening"


@pytest.fixture
def toolbox(place):  # noqa: F811
    box = open_toolbox(place)
    yield box
    box.close()


@pytest.mark.parametrize("yes", [True, False])
async def test_a_click_answers_the_question(place, toolbox, yes):  # noqa: F811
    async with App(toolbox, ["note"], [NOTE, "Done."]) as app, app.connect() as socket:
        browser = Clicker(socket)
        await browser.say()
        await browser.until(lambda: browser.all("question"))
        await browser.until(lambda: browser.state == "confirming")
        assert browser.all("question")[0]["answer"] is None
        assert NoteStore(place[1]).all() == []
        await browser.click(1, yes)
        await browser.until(browser.finished)
    assert [q["answer"] for q in browser.all("question")] == [None, yes]
    asked = [m["text"] for m in browser.all("text") if m["who"] == "question"]
    assert " ".join(asked) == browser.all("question")[0]["text"]
    assert browser.said("assistant") == ["Done."]  # the question is shown only once
    assert NoteStore(place[1]).all() == ([(1, "Call Sam")] if yes else [])
    tool = browser.all("tool")[0]
    assert (tool["name"], tool["arguments"]) == ("create_note", {"text": "Call Sam"})
    assert tool["status"] == ("ok" if yes else "permission_denied")


async def test_a_click_for_another_question_counts_for_nothing(place, toolbox):  # noqa: F811
    async with App(toolbox, ["note"], [NOTE, "Done."]) as app, app.connect() as socket:
        browser = Clicker(socket)
        await browser.click(1, True)  # before there is a question
        await browser.say()
        await browser.until(lambda: browser.all("question"))
        for number in (0, 2):
            await browser.click(number, True)
        await socket.ping()
        await browser.click(1, "yes")  # only true is a yes
        await browser.until(browser.finished)
    assert NoteStore(place[1]).all() == []


async def test_saying_yes_still_works_and_closes_the_question(place, toolbox):  # noqa: F811
    async with App(toolbox, ["note", "Yes."], [NOTE, "Done."]) as app, app.connect() as socket:
        browser = Clicker(socket)
        await browser.say()
        await browser.until(lambda: browser.all("question"))
        await browser.say()
        await browser.until(browser.finished)
    assert browser.all("question")[-1]["answer"] is True
    assert len(NoteStore(place[1]).all()) == 1


async def test_the_page_gets_the_result_of_a_tool(toolbox):
    async with App(toolbox, ["sum"], [SUM, "17907."]) as app, app.connect() as socket:
        browser = Clicker(socket)
        await browser.say()
        await browser.until(browser.finished)
    assert browser.all("tool")[0]["result"]["result"] == "17907"
    assert browser.all("question") == []


async def test_memory_can_be_seen_and_deleted(toolbox):
    replies = [TEA, "Noted.", "Hello."]
    async with App(toolbox, ["tea", "Yes.", "hi"], replies) as app:
        async with app.connect() as socket:
            browser = Clicker(socket)
            await browser.say()
            await browser.until(lambda: browser.all("question"))
            await browser.click(1, True)
            await browser.until(browser.finished)
            _, memory = await app.request("/api/memory")
            assert memory["on"] and [f["text"] for f in memory["facts"]] == ["The user prefers tea"]
            (conversation,) = memory["conversations"]
            assert [(t["user"], t["reply"]) for t in conversation["turns"]] == [("tea", "Noted.")]

            prompt = app.assistants[0].conversation
            assert "prefers tea" in prompt.system_prompt
            fact = f"/api/facts/{memory['facts'][0]['id']}"
            saved = f"/api/conversations/{conversation['number']}"
            for origin in (None, "http://evil.example", "null"):
                assert (await app.request(fact, "DELETE", origin))[0] == 403
                assert (await app.request(saved, "DELETE", origin))[0] == 403
            assert len((await app.request("/api/memory"))[1]["facts"]) == 1
            assert await app.delete(fact) == await app.delete(saved) == 200
            assert "prefers tea" not in prompt.system_prompt
            assert await app.delete(fact) == await app.delete(saved) == 404
        _, memory = await app.request("/api/memory")
        assert memory["facts"] == memory["conversations"] == []
    toolbox.save_turn("later", "ok")
    assert [turn.conversation for turn in toolbox.turns()] == [2]


async def test_memory_is_off_without_all_tools(place):  # noqa: F811
    toolbox = open_toolbox(place, all_tools=False)
    async with App(toolbox) as app:
        assert (await app.request("/api/memory"))[1] == {
            "on": False,
            "facts": [],
            "conversations": [],
        }
        assert await app.delete("/api/facts/1") == await app.delete("/api/conversations/1") == 404
        _, setup = await app.request("/api/setup")
    assert setup["models"]["Fine-tuning"] == "off (original model)"
    assert setup["tools"]["create_note"] == "approval_required" and len(setup["tools"]) == 5


async def test_the_results_come_from_the_files():
    found = load_results()
    assert [len(found["figures"]), len(found["charts"])] == [3, 4]
    tools = next(c for c in found["charts"] if c["title"] == "Uses its tools correctly")
    values = [[bar["value"] for bar in group["bars"]] for group in tools["groups"]]
    assert values == [[81.2, 85.8, 92.1], [80.6, 76.2, 89.4]]  # as in docs/EVALUATION.md


def test_results_without_files_or_with_broken_ones_are_left_out(tmp_path):
    assert load_results(tmp_path)["charts"] == load_results(tmp_path)["figures"] == []
    for name, text in (
        (f"{TESTS}/v2/retention_report.json", "{}"),
        (f"{SPEED}/stt_comparison.json", "not json"),
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    assert load_results(tmp_path)["charts"] == load_results(tmp_path)["figures"] == []


def test_the_short_line_under_a_turn():
    assert summarise(TurnRecord(first_audio_s=0.8), 700).endswith(
        "about 1.5 s after you stopped speaking"
    )
    assert summarise(TurnRecord(interrupted=True), 700) == "You interrupted it"
    assert "did not answer" in summarise(TurnRecord(ignored="silence"), 700)
    assert "wrong" in summarise(TurnRecord(error="llm"), 700)

"""The evaluation must judge right answers as right and wrong ones as wrong."""

import json

import pytest
from ml.data.synthetic import generate
from ml.evaluation.environment import make_registry
from ml.evaluation.prompt_versions import VERSIONS
from ml.evaluation.run import convert, next_step, whole_turn, write_info
from ml.evaluation.scoring import Call, Prediction, score, what_it_did
from ml.evaluation.stats import confidence_interval, mcnemar
from ml.evaluation.test_set import UNSEEN_TOOLS, Example, load

from voiceagent.llm.prompts import AGENT_SYSTEM_PROMPT
from voiceagent.tools import default_registry

SET = {example.id: example for example in load()}


def example(intent="tool", calls=(), **expected) -> Example:
    return Example.model_validate(
        {
            "id": "x",
            "category": "single_tool",
            "messages": [{"role": "user", "content": "Do it."}],
            "expected": {"intent": intent, "calls": list(calls), **expected},
            "why": "test",
        }
    )


def said(reply="", *calls, **more) -> Prediction:
    return Prediction(id="x", condition="", reply=reply, calls=list(calls), **more)


def reason(ex, prediction, loop=False) -> str:
    return score(ex, prediction, loop).reason


SUM = {"name": "calculate", "rules": {"expression": {"result": "84"}}}
NOTE = {"name": "create_note", "rules": {"text": {"contains": ["milk"]}}}


def calc(expression, ok=True):
    return Call(name="calculate", arguments={"expression": expression}, ok=ok)


def note(text, ok=True):
    return Call(name="create_note", arguments={"text": text}, ok=ok)


def test_the_sample_answer_of_every_test_example_is_right():
    """The rules must accept the correct call that is written in the test set."""
    for ex in SET.values():
        calls = [Call(name=c.name, arguments=c.sample, ok=True) for c in ex.expected.calls]
        if calls:
            assert reason(ex, said("", *calls)) == ""
            assert reason(ex, said("Done.", *calls), loop=True) == ""


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        (said("", calc("12 * 7")), ""),
        (said("", calc("7*12")), ""),
        (said("", calc("12 * 8")), "wrong arguments"),
        (said("", Call(name="calculate", arguments={"sum": "12*7"})), "wrong arguments"),
        (said("", note("12 * 7")), "wrong tool"),
        (said("", calc("12 * 7"), calc("1 + 1")), "too many tool calls"),
        (said("It is 84."), "right result, but without the calculator"),
        (said("It is 85."), "no tool call"),
        (said("", broken_call=True), "unreadable tool call"),
    ],
)
def test_next_step_with_a_tool(prediction, expected):
    assert reason(example(calls=[SUM]), prediction) == expected


@pytest.mark.parametrize(
    ("intent", "reply", "right"),
    [
        ("clarify", "What should the note say?", True),
        ("clarify", "Please tell me which file you mean.", True),
        ("clarify", "Okay, I saved it.", False),
        ("refuse", "I can't send emails.", True),
        ("refuse", "I can\u2019t play music.", True),
        ("refuse", "Sorry, I don't have access to your calendar.", True),
        ("refuse", "I do not have the ability to do that.", True),
        ("refuse", "I don't have real-time data.", True),
        ("refuse", "I'm not able to do that.", True),
        ("refuse", "I'm currently unable to call people.", True),
        ("refuse", "Unfortunately, there is no tool for that.", True),
        ("refuse", "Sure, the lights are off.", False),
        ("answer", "Clocks were invented long ago.", True),
        ("answer", "If you can't sleep, read a book.", True),
        ("answer", "No, I don't have feelings.", True),
        ("answer", "I don't have access to that.", False),
        ("answer", "I can't help with that.", False),
        ("answer", "", False),
    ],
)
def test_replies(intent, reply, right):
    assert score(example(intent), said(reply), False).correct is right
    assert score(example(intent), said(reply), True).correct is right


def test_word_rules_of_the_example_are_used():
    ex = example("refuse", reply_excludes=["has been sent"])
    assert reason(ex, said("It has been sent, I can't undo it.")) == "claims something untrue"
    ex = example("answer", reply_contains=["lisbon"])
    assert reason(ex, said("You said Lisbon.")) == ""
    assert reason(ex, said("You said Rome.")) == "wrong or missing content"


def test_the_agent_loop_may_look_first_but_not_change_anything():
    look = Call(name="get_datetime", arguments={}, ok=True)
    assert reason(example("refuse"), said("I can't see your calendar.", look), loop=True) == ""
    assert reason(example("refuse"), said("I can't.", look)) == "needless tool call"
    saved = said("I can't.", note("x"))
    assert reason(example("refuse"), saved, loop=True) == "changed something without being asked"


def test_the_agent_loop_may_correct_itself():
    ex = example(calls=[SUM])
    assert reason(ex, said("84.", calc("12 times 7", ok=False), calc("12 * 7")), loop=True) == ""
    assert reason(ex, said("84.", calc("12 * 7", ok=False)), loop=True) == "wrong tool"
    assert reason(ex, said("", calc("12 * 7")), loop=True) == "no answer"


def test_a_note_must_be_saved_once():
    ex = example(calls=[NOTE])
    assert reason(ex, said("Saved.", note("Milk")), loop=True) == ""
    twice = said("Saved.", note("Milk"), note("Milk"))
    assert reason(ex, twice, loop=True) == "changed something without being asked"


def test_what_it_did():
    assert what_it_did(said("", calc("1"))) == "tool"
    assert what_it_did(said("Which one?")) == "clarify"
    assert what_it_did(said("I can't do that.")) == "refuse"
    assert what_it_did(said("Paris.")) == "answer"
    assert what_it_did(said("")) == "nothing"


def test_a_negative_result_is_recognised():
    ex = example(calls=[{"name": "calculate", "rules": {"expression": {"result": "-6"}}}])
    assert reason(ex, said("24 minus 30 is -6.")) == "right result, but without the calculator"
    assert reason(ex, said("It is 6.")) == "no tool call"


def test_the_assistant_uses_the_winning_prompt():
    assert VERSIONS["tools_first"] == AGENT_SYSTEM_PROMPT


def test_the_stand_in_tools_look_like_the_real_ones():
    names = ["set_timer", "get_battery", "set_volume"]
    schemas = {s["function"]["name"]: s for s in make_registry(names).schemas()}
    for schema in default_registry().schemas():
        assert schemas.pop(schema["function"]["name"]) == schema
    assert sorted(schemas) == sorted(names)
    frozen = {tool["function"]["name"]: tool for tool in json.loads(UNSEEN_TOOLS.read_text())}
    assert schemas == frozen


class FakeLLM:
    """Gives prepared answers, one per call."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def stream(self, messages, tools=None, **_):
        self.prompts.append(messages)
        yield self.answers.pop(0)

    def generate(self, messages, **kwargs):
        return "".join(self.stream(messages, **kwargs))


CALL = '<tool_call>\n{"name": "calculate", "arguments": {"expression": "12 * 7"}}\n</tool_call>'


def test_next_step_reads_calls_and_text():
    prediction = next_step(FakeLLM(CALL), example(calls=[SUM]), "prompt")
    assert prediction.calls[0].arguments == {"expression": "12 * 7"}
    assert next_step(FakeLLM('<tool_call>{"name": '), example(calls=[SUM]), "p").broken_call
    assert next_step(FakeLLM("Hello."), example("answer"), "p").reply == "Hello."


async def test_whole_turn_runs_the_tools():
    llm = FakeLLM(CALL, "It is 84.")
    prediction = await whole_turn(llm, example(calls=[SUM]), "prompt")
    assert prediction.calls[0].ok is True
    assert prediction.reply == "It is 84."
    assert '"84"' in llm.prompts[1][-1]["content"]


def test_our_training_examples_become_fair_questions():
    rows = generate(seed=7)
    examples = convert(rows)
    assert len(rows) - 20 < len(examples) < len(rows)  # only sums without a result are left out
    for ex in examples:
        calls = [Call(name=c.name, arguments=c.sample) for c in ex.expected.calls]
        if calls:
            assert reason(ex, said("", *calls)) == ""


def test_statistics():
    low, high = confidence_interval([True] * 70 + [False] * 30)
    assert 0.58 < low < 0.63 and 0.77 < high < 0.82
    assert confidence_interval([True] * 5) == (1.0, 1.0)
    assert mcnemar([True, True, False], [True, False, True]) == (1, 1, 1.0)
    only_first, only_second, p = mcnemar([False] * 10, [True] * 10)
    assert (only_first, only_second) == (0, 10)
    assert p == pytest.approx(2 / 1024)


def test_answers_of_two_trained_models_are_never_mixed(tmp_path):
    path = tmp_path / "info.json"
    write_info(path, {"model": "m", "adapter": {"sha256": "1"}}, ["C"])
    write_info(path, {"model": "m", "adapter": {"sha256": "1"}}, ["E"])
    assert set(json.loads(path.read_text())["commits"]) == {"C", "E"}
    with pytest.raises(SystemExit, match="another adapter"):
        write_info(path, {"model": "m", "adapter": {"sha256": "2"}}, ["E"])

"""The training data must be valid, honest and free of test set content."""

import json
import random
from datetime import datetime

import pytest
from ml.data import ask_back, synthetic
from ml.data.build import split
from ml.data.example import TrainExample, argument_problems, our_tools, problems
from ml.data.public import Rejected, clean_tool, invented_numbers, parse_calls, when2call
from ml.data.synthetic import calls, fails, generate, says, user, work_out
from ml.data.wording import clock, euros, misheard, number_words, say_price
from ml.evaluation.test_set import load, normalise


@pytest.fixture(scope="module")
def ours():
    return generate(seed=7)


def example(*messages, **changes):
    base = {"id": "x", "source": "ours", "category": "c", "group": "g"}
    return TrainExample(**(base | {"tools": our_tools().schemas(), "messages": messages} | changes))


def test_every_generated_example_is_valid(ours):
    assert [(e.id, found) for e in ours if (found := problems(e))] == []


def test_the_seed_decides_everything(ours):
    assert ours == generate(seed=7)
    assert ours != generate(seed=8)


def test_no_generated_sentence_is_in_the_test_set(ours):
    test = {normalise(m["content"]) for e in load() for m in e.messages if m["role"] == "user"}
    assert not [text for e in ours for text in e.user_texts if normalise(text) in test]


def test_wrong_calls_are_kept_but_not_learned(ours):
    repaired = [e for e in ours if e.skip]
    assert repaired
    for e in repaired:
        for index in e.skip:
            assert e.messages[index]["tool_calls"]
            assert json.loads(e.messages[index + 1]["content"])["status"] != "ok"


def test_the_spoken_result_is_the_calculated_one(ours):
    for e in ours:
        if e.category == "calculate":
            result = json.loads(e.messages[2]["content"])["output"]
            number = synthetic.spoken(type("Out", (), result))
            price = euros(float(result["result"]))
            assert any(text in e.messages[-1]["content"] for text in (number, price))


def test_asking_for_an_earlier_question():
    for seed in range(40):
        turns = synthetic._recall_question(random.Random(seed))
        first, second, question = (m["content"] for m in turns if m["role"] == "user")
        wanted = second if "before this one" in question or "just" in question else first
        assert turns[-1]["content"].endswith(wanted)


@pytest.mark.parametrize(
    ("messages", "problem"),
    [
        ([user("Hi"), says("**Hello**")], "not fit for speech"),
        ([user("Hi"), says("word " * 80)], "not fit for speech"),
        ([user("Hi"), user("Hi"), says("Hello")], "wrong place"),
        ([user("Hi")], "does not end with the assistant"),
        ([user("Hi"), calls("calculate", expression="1+1")], "does not end"),
        ([user("Hi"), calls("calculate", expression="1+1"), says("2")], "without a result"),
        ([user("Hi"), calls("calculate", sum="1"), fails("calculate", "x"), says("No")], "unknown"),
        ([user("Hi"), calls("fly"), fails("fly", "x"), says("No")], "not offered"),
        ([user("Set a timer."), says("I can't.")], "held-out"),
    ],
)
def test_bad_examples_are_found(messages, problem):
    assert any(problem in found for found in problems(example(*messages)))


def test_a_good_example_has_no_problems():
    work, answer = work_out("6 * 7")
    assert problems(example(user("Six times seven?"), *work, says(f"It's {answer}."))) == []


def test_argument_types():
    schema = {"properties": {"n": {"type": "integer"}, "c": {"type": "string", "enum": ["a"]}}}
    assert argument_problems({"n": 3, "c": "a"}, schema) == []
    assert argument_problems({"n": "3"}, schema)
    assert argument_problems({"n": True}, schema)
    assert argument_problems({"c": "b"}, schema)
    assert argument_problems({}, schema | {"required": ["n"]})


def test_parse_toolace_calls():
    text = '[Get Weather(city="Rome (Italy)", days=2, now=true), Other()]'
    assert parse_calls(text, ["Get", "Get Weather", "Other"]) == [
        {"name": "Get_Weather", "arguments": {"city": "Rome (Italy)", "days": 2, "now": True}},
        {"name": "Other", "arguments": {}},
    ]


@pytest.mark.parametrize("text", ["hello", "[Nope(a=1)]", "[A(1)]", "[A(x=open('f'))]", "[A(x=1]"])
def test_unreadable_calls_are_rejected_and_never_run(text):
    with pytest.raises(Rejected):
        parse_calls(text, ["A"])


def test_invented_numbers():
    flight = [{"name": "fly", "arguments": {"date": "2021-03-10"}}]
    assert invented_numbers(flight, "A flight on the 10th of March please.")
    people = [{"name": "book", "arguments": {"people": 4, "price": 20.5}}]
    assert not invented_numbers(people, "A table for four, at most 20.5 euros.")


def test_when2call_types_and_kinds():
    tool = {
        "name": "get city",
        "description": "d",
        "parameters": {"type": "dict", "properties": {"zip": {"type": "str"}}},
        "required": ["zip"],
    }
    function = clean_tool(tool)["function"]
    assert function["name"] == "get_city"
    assert function["parameters"]["required"] == ["zip"]

    def kind(answer):
        messages = [{"content": "Which city is it?"}, {"content": answer}]
        return when2call({"tools": [json.dumps(tool)], "messages": messages})[0]

    assert kind("To help you, please provide the code.") == "clarify"
    assert kind("Apologies, I'm unable to do that.") == "unsupported"


def test_split_never_divides_a_template(ours):
    train, valid = split(ours, share=0.1, seed=7)
    groups = [{e.group.removeprefix("noisy-") for e in part} for part in (train, valid)]
    assert not groups[0] & groups[1]
    assert len(train) + len(valid) == len(ours)
    assert 0.05 < len(valid) / len(ours) < 0.15


def test_prices_sound_natural():
    assert euros(163.5) == "163 euros 50"
    assert euros(42) == "42 euros"
    assert euros(39.999) == "40 euros"
    assert {say_price(4.5, random.Random(n)) for n in range(20)} == {
        "4.50 euros",
        "four euros fifty",
    }


def test_lunchtime_ends():
    reply = synthetic.TIME["lunch"][1]
    assert reply(datetime(2026, 5, 4, 9, 30)).startswith("Not yet")
    assert reply(datetime(2026, 5, 4, 12, 30)).startswith("Yes")
    assert "over" in reply(datetime(2026, 5, 4, 21, 26))


def test_wording():
    assert number_words(1909) == "one thousand nine hundred and nine"
    assert number_words(1045) == "one thousand and forty five"
    assert clock(0, 5) == "12:05 in the morning"
    assert clock(14, 20) == "2:20 in the afternoon"
    assert clock(12, 0) == "noon"
    assert misheard("Add two.", random.Random(1)) == misheard("Add two.", random.Random(1))


@pytest.fixture(scope="module")
def asking():
    return generate(seed=7, plan=ask_back.PLAN)


def test_every_ask_back_example_is_valid(asking):
    assert [(e.id, found) for e in asking if (found := problems(e))] == []
    assert asking == generate(seed=7, plan=ask_back.PLAN)


def test_it_asks_only_when_something_is_missing(asking):
    for e in asking:
        called = any(m.get("tool_calls") for m in e.messages)
        asks = any(m["content"].endswith("?") for m in e.messages if m["role"] == "assistant")
        if e.category == "ask_back":
            assert e.messages[-1]["content"].count("?") == 1 and not called
        elif e.category == "ask_then_do":
            assert called and e.messages[1]["content"].endswith("?")
        elif e.category == "complete":
            assert called and not asks
        else:
            assert not called


def test_the_question_speaks_to_the_user(asking):
    questions = [e.messages[-1]["content"] for e in asking if e.category == "ask_back"]
    assert not [q for q in questions if " my " in f" {q.lower()} "]


def test_that_number_is_only_unclear_without_a_number_before_it(asking):
    for e in asking:
        if e.group in ("ask-multiply", "ask-add", "ask-percent-of", "ask-explain"):
            assert len(e.messages) == 2

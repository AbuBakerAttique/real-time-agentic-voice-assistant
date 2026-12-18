"""The checks of the evaluation test set must themselves be right."""

import json
from collections import Counter

import pytest
from ml.evaluation.test_set import (
    FROZEN,
    SETS,
    TEST_SET,
    ArgumentRule,
    Example,
    contains_any,
    fingerprint,
    load,
    normalise,
    problems,
)


def example(**changes):
    base = {
        "id": "x-1",
        "category": "single_tool",
        "messages": [{"role": "user", "content": "How much is nineteen plus four?"}],
        "expected": {
            "intent": "tool",
            "calls": [
                {
                    "name": "calculate",
                    "rules": {"expression": {"result": "23"}},
                    "sample": {"expression": "19 + 4"},
                }
            ],
        },
        "why": "test",
    }
    return Example.model_validate(base | changes)


def expecting(**call):
    return {"intent": "tool", "calls": [call]}


@pytest.mark.parametrize("name", list(SETS))
def test_the_real_sets_have_no_problems(name):
    assert problems(load(SETS[name].path)) == []


@pytest.mark.parametrize("name", list(SETS))
def test_the_real_sets_are_complete_and_frozen(name):
    path, frozen, target = SETS[name]
    assert Counter(example.category for example in load(path)) == target
    assert fingerprint(path) == frozen, "the frozen test set was changed"


def test_the_sets_share_no_question():
    first, second = (
        {normalise(example.last_user_text) for example in load(part.path)} for part in SETS.values()
    )
    assert not first & second


def test_fingerprint_ignores_reviews_but_not_content(tmp_path):
    copy = tmp_path / "set.jsonl"
    text = TEST_SET.read_text(encoding="utf-8")
    copy.write_text(text.replace('"reviewed": true', '"reviewed": false'), encoding="utf-8")
    assert fingerprint(copy) == FROZEN
    copy.write_text(text.replace("midnight", "noon", 1), encoding="utf-8")
    assert fingerprint(copy) != FROZEN


def test_a_good_example_has_no_problems():
    assert problems([example()]) == []


@pytest.mark.parametrize("expression", ["12*7", "7 * 12", "84", "(6+6)*7"])
def test_every_way_to_write_the_sum_is_right(expression):
    assert ArgumentRule(result="84").accepts(expression)


@pytest.mark.parametrize("expression", ["12*8", "twelve", "", "1/0"])
def test_a_wrong_sum_is_wrong(expression):
    assert not ArgumentRule(result="84").accepts(expression)


def test_text_rules():
    rule = ArgumentRule(contains=["meeting", "thursday|thu"], excludes=["tuesday"])
    assert rule.accepts("Group meeting on Thursday.")
    assert not rule.accepts("Group meeting moved from Tuesday to Thursday.")
    assert not rule.accepts("Group meeting.")


@pytest.mark.parametrize(
    ("text", "option", "found"),
    [
        ("It is in resample.py.", ".py", True),
        ("I couldn’t save it", "'t", True),
        ("the note", "no", False),
        ("end_silence_ms", "silence", True),
        ("It is at least", "'t", False),
    ],
)
def test_word_matching(text, option, found):
    assert contains_any(text, [option]) is found


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"messages": [{"role": "user", "content": "what time is it"}]}, "already tried"),
        ({"messages": [{"role": "assistant", "content": "Hi"}]}, "must start"),
        ({"expected": expecting(name="send_email")}, "not offered"),
        ({"expected": expecting(name="calculate")}, "not a valid call"),
        (
            {
                "expected": expecting(
                    name="calculate",
                    rules={"expression": {"result": "24"}},
                    sample={"expression": "19 + 4"},
                )
            },
            "breaks its own rule",
        ),
        ({"unseen_tools": ["set_timer"]}, "does not fit the category"),
    ],
)
def test_mistakes_are_found(changes, message):
    bad = {
        "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    } | changes
    found = problems([example(**bad)])
    assert any(message in text for text in found), found


def test_duplicates_are_found():
    found = problems([example(), example()])
    assert any("id used 2 times" in text for text in found)
    assert any("same conversation twice" in text for text in found)


def test_a_call_without_a_result_is_found():
    call = {"name": "get_datetime", "arguments": {}}
    messages = [
        {"role": "user", "content": "Time please"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "user", "content": "Hello?"},
    ]
    assert "result" in json.dumps(problems([example(messages=messages)]))

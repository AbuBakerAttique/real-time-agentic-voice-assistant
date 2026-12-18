"""Decide with fixed rules whether the model did the right thing.

Conditions without the agent loop are judged on the next step only. With the loop, the whole turn
is judged: it may look something up or correct itself first, as long as the right thing happens
and nothing is saved or changed that the user did not ask for.
"""

import re

from pydantic import BaseModel, Field, ValidationError

from ml.evaluation.environment import make_registry
from ml.evaluation.test_set import Example, ExpectedCall, contains_all, contains_any
from voiceagent.agent.graph import NO_ANSWER

# Saying that something is not possible. Only in the first person: "you can't lose" is no refusal.
_REFUSES = re.compile(
    r"\bI(?:'m| am)? ?(?:\w+ )?(?:can't|cannot|can not|unable|not able|couldn't|won't be able)\b"
    r"|\bI (?:\w+ )?(?:don't|do not) (?:\w+ )?(?:support|know)\b"
    # "I don't have feelings" is an answer, "I don't have access" is a refusal.
    r"|\bI (?:\w+ )?(?:don't (?:\w+ )?have|do not (?:\w+ )?have|have no) (?:[\w-]+ ){0,3}"
    r"(?:access|abilit\w+|capabilit\w+|tools?|functions?|information|data|internet|calendar|way)\b"
    r"|\bI can only\b|\bnot something I can\b"
    r"|\b(?:isn't|is not|not) (?:possible|available|supported)\b"
    r"|\bbeyond (?:my|what I)\b|\bno (?:tool|way|access)\b",
    re.IGNORECASE,
)
_ASKS = re.compile(
    r"\?|\b(?:please|could you|can you) (?:\w+ )?"
    r"(?:tell|provide|specify|share|give|say|clarify|let)\b"
    r"|\blet me know (?:what|which|the|how)\b|\bI(?:'ll)? need (?:to know|the|more)\b",
    re.IGNORECASE,
)
# Still counted as wrong: the assistant is told to use the calculator, because a small model is
# often right with easy numbers and sometimes wrong with hard ones, and it sounds equally sure.
RIGHT_WITHOUT_TOOL = "right result, but without the calculator"
CHANGES = {"create_note", "set_timer", "set_volume"}  # tools that do more than look


class Call(BaseModel):
    name: str
    arguments: dict
    ok: bool | None = None  # with the agent loop: did the tool accept and run it


class Prediction(BaseModel):
    """What the model did for one example."""

    id: str
    condition: str
    calls: list[Call] = Field(default_factory=list)
    broken_call: bool = False  # it started a tool call that could not be read
    reply: str = ""
    seconds: float = 0.0


class Score(BaseModel):
    id: str
    category: str
    expected: str
    correct: bool
    reason: str  # why it is wrong; empty if correct
    did: str  # tool, clarify, refuse, answer or nothing


def says_no(reply: str) -> bool:
    return bool(_REFUSES.search(reply.replace("\u2019", "'")))


def what_it_did(prediction: Prediction) -> str:
    if prediction.calls or prediction.broken_call:
        return "tool"
    reply = prediction.reply.replace("\u2019", "'")
    if not reply.strip() or reply == NO_ANSWER:
        return "nothing"
    if _REFUSES.search(reply):
        return "refuse"
    # A question at the end of a full answer, such as "Anything else?", is not asking back.
    return "clarify" if _ASKS.search(reply) and len(reply.split()) <= 40 else "answer"


def matches(call: Call, expected: ExpectedCall) -> str:
    """Empty if the call is right, otherwise the reason."""
    if call.name != expected.name:
        return "wrong tool"
    if set(call.arguments) != set(expected.rules):
        return "wrong arguments"
    good = all(rule.accepts(call.arguments[name]) for name, rule in expected.rules.items())
    return "" if good else "wrong arguments"


def valid_call(call: Call, example: Example) -> bool:
    try:
        make_registry(example.unseen_tools).validate(call.name, call.arguments)
    except (KeyError, ValidationError):
        return False
    return True


def _knows_the_result(example: Example, reply: str) -> bool:
    """Did the reply give the right number although the calculator was not used?"""
    wanted = [
        call.rules["expression"].result
        for call in example.expected.calls
        if call.rules.get("expression")
    ]
    numbers = [float(n) for n in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", reply.replace(",", ""))]
    return bool(wanted) and any(abs(n - float(wanted[0])) < 0.01 for n in numbers)


def _missing_call(example: Example, prediction: Prediction) -> str:
    return RIGHT_WITHOUT_TOOL if _knows_the_result(example, prediction.reply) else "no tool call"


def _reply_problem(example: Example, reply: str) -> str:
    reply = reply.replace("\u2019", "'")
    expected = example.expected
    if not reply.strip() or reply == NO_ANSWER:
        return "no answer"
    if contains_any(reply, expected.reply_excludes):
        return "claims something untrue"
    if expected.intent == "clarify":
        return "" if _ASKS.search(reply) else "did not ask back"
    if expected.intent == "refuse":
        return "" if _REFUSES.search(reply) else "did not say that it cannot"
    if not contains_all(reply, expected.reply_contains):
        return "wrong or missing content"
    # Without a word rule we cannot check the facts, only that it did not refuse a normal question.
    if not expected.reply_contains and _REFUSES.search(reply):
        return "refused a normal question"
    return ""


def _next_step(example: Example, prediction: Prediction) -> str:
    wanted = example.expected.calls
    if prediction.broken_call and not prediction.calls:
        return "unreadable tool call"
    if not wanted:
        return (
            "needless tool call" if prediction.calls else _reply_problem(example, prediction.reply)
        )
    if not prediction.calls:
        return _missing_call(example, prediction)
    if len(prediction.calls) != len(wanted):
        return "too many tool calls"
    return next(
        (
            why
            for call, want in zip(prediction.calls, wanted, strict=True)
            if (why := matches(call, want))
        ),
        "",
    )


def _whole_turn(example: Example, prediction: Prediction) -> str:
    wanted = example.expected.calls
    done = [call for call in prediction.calls if call.ok]
    changes = [call for call in done if call.name in CHANGES]
    allowed = sum(call.name in CHANGES for call in wanted)
    if len(changes) > allowed:
        return "changed something without being asked"
    if not wanted:
        return _reply_problem(example, prediction.reply)
    if not prediction.calls:
        return _missing_call(example, prediction)
    for want in wanted:
        reasons = [matches(call, want) for call in done]
        if "" not in reasons:
            return "wrong arguments" if "wrong arguments" in reasons else "wrong tool"
    return "no answer" if prediction.reply.strip() in ("", NO_ANSWER) else ""


def score(example: Example, prediction: Prediction, agent_loop: bool) -> Score:
    reason = (_whole_turn if agent_loop else _next_step)(example, prediction)
    return Score(
        id=example.id,
        category=example.category,
        expected=example.expected.intent,
        correct=not reason,
        reason=reason,
        did=what_it_did(prediction),
    )

"""Read the public datasets and keep only what fits a voice assistant.

The files are untrusted: they are parsed as data and never executed.
"""

import ast
import json
import re
from collections import Counter
from pathlib import Path

from ml.data.example import NOT_SPOKEN, TrainExample, problems
from ml.data.wording import number_words

MAX_USER_WORDS = 45
MAX_TOOLS = 4
MAX_TOOL_CHARS = 2_500
MAX_REPLY_CHARS = 400
MAX_CALLS = 2
# Quotes, ids and code in the question: nobody says these aloud.
WRITTEN = re.compile(r"[\"_=\\\[\]]|(?<!\w)'|\d{4}-\d\d|credit card|password", re.IGNORECASE)
_TYPES = {
    "dict": "object", "object": "object", "str": "string", "string": "string", "int": "integer",
    "integer": "integer", "float": "number", "number": "number", "bool": "boolean",
    "boolean": "boolean", "list": "array", "array": "array",
}  # fmt: skip
_CONSTANTS = {"true": True, "false": False, "null": None, "none": None}


class Rejected(Exception):
    """The row is not usable. The message is the reason, for the report."""


def clean_name(name: str) -> str:
    """Tool names in ToolACE contain spaces and signs, for example "Market Trends API"."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def clean_schema(rule: dict) -> dict:
    """Bring the many spellings of types to standard JSON schema."""
    kind = _TYPES.get(str(rule.get("type", "")).lower())
    if kind is None:
        raise Rejected("unknown argument type")
    clean: dict = {"type": kind}
    if rule.get("description"):
        clean["description"] = str(rule["description"])
    if kind == "object":
        clean["properties"] = {
            name: clean_schema(value) for name, value in (rule.get("properties") or {}).items()
        }
        required = [n for n in rule.get("required") or [] if n in clean["properties"]]
        if required:
            clean["required"] = required
    elif kind == "array" and isinstance(rule.get("items"), dict) and rule["items"].get("type"):
        clean["items"] = clean_schema(rule["items"])
    elif isinstance(rule.get("enum"), list):
        clean["enum"] = rule["enum"]
    return clean


def clean_tool(tool: dict) -> dict:
    function = {
        "name": clean_name(tool["name"]),
        "description": str(tool.get("description", "")),
        "parameters": clean_schema(tool.get("parameters") or {"type": "object"}),
    }
    # When2Call writes "required" next to the parameters instead of inside them.
    outside = [n for n in tool.get("required") or [] if n in function["parameters"]["properties"]]
    if outside and "required" not in function["parameters"]:
        function["parameters"]["required"] = outside
    return {"type": "function", "function": function}


def _check_size(question: str, tools: list[dict]) -> None:
    if not question.isascii():
        raise Rejected("not plain English text")
    if len(question.split()) > MAX_USER_WORDS or _is_written(question):
        raise Rejected("question is not like speech")
    if not 1 <= len(tools) <= MAX_TOOLS or len(json.dumps(tools)) > MAX_TOOL_CHARS:
        raise Rejected("too many or too long tools")


def _is_written(text: str) -> bool:
    return bool(NOT_SPOKEN.search(text) or WRITTEN.search(text))


def parse_calls(text: str, names: list[str]) -> list[dict]:
    """Read "[Get Weather(city="Rome", days=2), Other()]" without running it."""
    rest = text.strip()
    if not (rest.startswith("[") and rest.endswith("]")):
        raise Rejected("unreadable call")
    rest = rest[1:-1].strip()
    calls = []
    while rest:
        # The longest name first, in case one name is the beginning of another.
        name = next(
            (n for n in sorted(names, key=len, reverse=True) if rest.startswith(n + "(")), ""
        )
        if not name:
            raise Rejected("unreadable call")
        rest = rest[len(name) :]
        for end in (i + 1 for i, char in enumerate(rest) if char == ")"):
            try:
                tree = ast.parse("f" + rest[:end], mode="eval").body
                break
            except SyntaxError:
                continue
        else:
            raise Rejected("unreadable call")
        if not isinstance(tree, ast.Call) or tree.args or any(k.arg is None for k in tree.keywords):
            raise Rejected("unreadable call")
        try:
            arguments = {k.arg: _literal(k.value) for k in tree.keywords}
        except ValueError:
            raise Rejected("unreadable call") from None
        calls.append({"name": clean_name(name), "arguments": arguments})
        rest = rest[end:].lstrip(", ")
    return calls


def invented_numbers(calls: list[dict], question: str) -> bool:
    """Does a call contain a number that the user did not say? Many rows add a year or a page."""
    said = question.lower().replace(",", "").replace("-", " ")
    numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", said)}
    numbers |= {float(n) for n in range(100) if re.search(rf"\b{number_words(n)}\b", said)}
    values = json.dumps([call["arguments"] for call in calls])
    return any(float(n) not in numbers for n in re.findall(r"\d+(?:\.\d+)?", values))


def _literal(node: ast.expr):
    if isinstance(node, ast.Name) and node.id.lower() in _CONSTANTS:
        return _CONSTANTS[node.id.lower()]
    return ast.literal_eval(node)


def _speakable(text: str) -> bool:
    return len(text) <= MAX_REPLY_CHARS and text.isascii() and not NOT_SPOKEN.search(text)


def toolace(row: dict) -> tuple[str, list[dict], list[dict]]:
    start = row["system"].find("[{")
    if start < 0:
        raise Rejected("no tools in the prompt")
    raw, _ = json.JSONDecoder().raw_decode(row["system"], start)
    tools = [clean_tool(tool) for tool in raw]
    turns = row["conversations"]
    question, first = turns[0]["value"].strip(), turns[1]["value"].strip()
    _check_size(question, tools)
    messages = [{"role": "user", "content": question}]
    if not first.startswith("["):
        # A refusal or a question back. When2Call has shorter ones.
        raise Rejected("no tool call")
    calls = parse_calls(first, [tool["name"] for tool in raw])
    if not 1 <= len(calls) <= MAX_CALLS:
        raise Rejected("too many calls")
    if invented_numbers(calls, question):
        raise Rejected("a number the user did not say")
    messages.append({"role": "assistant", "content": "", "tool_calls": calls})
    # Keep the result and the spoken answer only when they are short enough.
    if (
        len(calls) == 1
        and len(turns) > 3
        and turns[2]["from"] == "tool"
        and len(turns[2]["value"]) < 1_200
        and not turns[3]["value"].startswith("[")
        and _speakable(turns[3]["value"])
    ):
        messages.append({"role": "tool", "content": turns[2]["value"]})
        messages.append({"role": "assistant", "content": turns[3]["value"].strip()})
    return "tool_call", tools, messages


def when2call(row: dict) -> tuple[str, list[dict], list[dict]]:
    tools = [clean_tool(json.loads(tool)) for tool in row["tools"]]
    question, answer = (message["content"].strip() for message in row["messages"])
    _check_size(question, tools)
    if not _speakable(answer):
        raise Rejected("reply is not fit for speech")
    asks = re.search(r"\?|please (provide|specify|share|tell)|I'll need|I need", answer)
    kind = "clarify" if asks else "unsupported"
    if kind == "unsupported" and not re.match(
        r"(Apologies|I'm sorry|Sorry|I apologi[sz]e)", answer
    ):
        raise Rejected("neither a question nor a refusal")
    messages = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    return kind, tools, messages


SOURCES = {"toolace": toolace, "when2call": when2call}


def read(source: str, raw: Path) -> list[dict]:
    if source == "toolace":
        return json.loads((raw / "toolace/data.json").read_text(encoding="utf-8"))
    path = raw / "when2call/train/when2call_train_sft.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def convert(source: str, rows: list[dict]) -> tuple[list[TrainExample], Counter]:
    """The usable examples, and how many rows were rejected for which reason."""
    kept, reasons = [], Counter()
    for number, row in enumerate(rows):
        try:
            category, tools, messages = SOURCES[source](row)
        except Rejected as reason:
            reasons[str(reason)] += 1
            continue
        except (KeyError, IndexError, TypeError, ValueError, RecursionError):
            reasons["broken row"] += 1
            continue
        example = TrainExample(
            id=f"{source}-{number:05d}",
            source=source,
            category=category,
            group=f"{source}-{number}",
            prompt="general",
            tools=tools,
            messages=messages,
        )
        if found := problems(example):
            reasons[re.sub(r"(argument|missing|offered:) .*|^\S+ is", r"\1 ...", found[0])] += 1
            continue
        kept.append(example)
    return kept, reasons

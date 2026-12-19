"""The data behind the Memory, Results and Setup views."""

from collections.abc import Callable
from dataclasses import asdict, dataclass

from voiceagent.api.results import load_results
from voiceagent.app import Toolbox


@dataclass(frozen=True)
class Page:
    method: str
    path: str
    answer: Callable  # gets the numbers from the path; None means "not found"


def pages(toolbox: Toolbox, setup: dict) -> list[Page]:
    def memory() -> dict:
        conversations: dict[int, list[dict]] = {}
        for turn in toolbox.turns():
            conversations.setdefault(turn.conversation, []).append(asdict(turn))
        return {
            "on": toolbox.keeps_history,
            "facts": [asdict(fact) for fact in reversed(toolbox.facts())],
            "conversations": [
                {"number": number, "turns": turns}
                for number, turns in reversed(conversations.items())
            ],
        }

    return [
        Page("GET", "/api/setup", lambda: setup),
        Page("GET", "/api/results", load_results),
        Page("GET", "/api/memory", memory),
        Page("DELETE", "/api/facts/{number:int}", lambda number: toolbox.forget(number) or None),
        Page(
            "DELETE",
            "/api/conversations/{number:int}",
            lambda number: toolbox.delete_conversation(number) or None,
        ),
    ]

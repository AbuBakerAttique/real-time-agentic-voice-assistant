"""Short-term conversation memory: the messages sent to the LLM on every turn.

An LLM has no memory between calls. "Context carries across turns" only because each
request contains the earlier turns. A longer prompt takes longer to read, so at most the
last `max_turns` user/assistant exchanges are kept. Long-term memory (facts that should
survive a restart) is a different mechanism, built in Phase 12.

When the limit is passed, a third of the turns is dropped at once. Dropping one per turn
would change the start of every prompt, and the LLM engine could never reuse its cache
of the earlier turns.

A turn is committed only when its reply is complete. If the LLM fails half-way, the
user's message is not stored either, so the history never holds a question without an
answer, and user and assistant messages always alternate.
"""

from dataclasses import dataclass, field


@dataclass
class Conversation:
    system_prompt: str
    max_turns: int = 12
    turns: list[tuple[str, str]] = field(default_factory=list)  # (user, assistant)

    def messages_for(self, user_text: str) -> list[dict]:
        """The full prompt for a new user message: system, recent turns, new message."""
        messages = [{"role": "system", "content": self.system_prompt}]
        for user, assistant in self.turns:
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": assistant})
        messages.append({"role": "user", "content": user_text})
        return messages

    def commit(self, user_text: str, reply: str) -> None:
        self.turns.append((user_text, reply))
        if len(self.turns) > self.max_turns:
            del self.turns[: max(1, self.max_turns // 3)]

    def clear(self) -> None:
        self.turns.clear()

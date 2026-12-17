"""Stream the LLM's reply to a user message and record the finished turn."""

import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass

from voiceagent.agent.graph import Agent, Ask
from voiceagent.core.workers import stream_mlx
from voiceagent.llm.conversation import Conversation
from voiceagent.llm.engine import LLMEngine


@dataclass
class ReplyStats:
    first_token_s: float = 0.0  # first text or question for the user: what they wait for
    total_s: float = 0.0
    tokens: int = 0
    text: str = ""
    messages: list[dict] | None = None  # with the tool calls and results, if there were any

    @property
    def tokens_per_s(self) -> float:
        generating = self.total_s - self.first_token_s
        return (self.tokens - 1) / generating if self.tokens > 1 and generating > 0 else 0.0


async def stream_reply(
    llm: LLMEngine | Agent,
    conversation: Conversation,
    user_text: str,
    stats: ReplyStats | None = None,
    commit: bool = True,
    ask: Ask | None = None,
) -> AsyncIterator[str]:
    """Yield reply text piece by piece (one token each), as the model produces it.

    The turn is stored in the conversation only if the reply finishes. If generation
    fails or the caller stops early, the history is left as it was. With commit=False
    the caller stores it, e.g. only after the reply has also been spoken. `ask` is how an
    Agent gets the user's approval.
    """
    stats = stats if stats is not None else ReplyStats()
    messages = conversation.messages_for(user_text)
    pieces: list[str] = []
    start = time.perf_counter()

    async def timed_ask(question: str) -> bool:
        # The user's own thinking time must not count as our delay.
        if not stats.first_token_s:
            stats.first_token_s = time.perf_counter() - start
        return await ask(question)

    if isinstance(llm, Agent):  # may run tools in between; only the text arrives here
        source = llm.reply(messages, timed_ask if ask is not None else None)
    else:
        source = stream_mlx(lambda: llm.stream(messages))
    async with aclosing(source) as tokens:
        async for piece in tokens:
            if not stats.first_token_s:
                stats.first_token_s = time.perf_counter() - start
            pieces.append(piece)
            stats.tokens += 1
            yield piece
    stats.total_s = time.perf_counter() - start
    stats.text = "".join(pieces).strip()
    if isinstance(llm, Agent):
        stats.messages = llm.turn_messages
    if commit:
        conversation.commit(user_text, stats.text, stats.messages)

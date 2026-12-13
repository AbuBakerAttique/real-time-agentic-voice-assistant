"""Streaming a reply and committing the turn, with a fake LLM."""

from contextlib import aclosing

import pytest

from voiceagent.llm.conversation import Conversation
from voiceagent.pipeline.responder import ReplyStats, stream_reply


class FakeLLM:
    def __init__(self, pieces, fail_after=None):
        self.pieces = pieces
        self.fail_after = fail_after
        self.seen_messages = None

    def stream(self, messages):
        self.seen_messages = messages
        for i, piece in enumerate(self.pieces):
            if i == self.fail_after:
                raise RuntimeError("out of memory")
            yield piece


async def test_reply_is_streamed_and_committed():
    llm = FakeLLM(["Paris", " is", " the", " capital."])
    conversation = Conversation("system")
    stats = ReplyStats()
    pieces = [p async for p in stream_reply(llm, conversation, "Capital of France?", stats)]
    assert pieces == ["Paris", " is", " the", " capital."]
    assert conversation.turns == [("Capital of France?", "Paris is the capital.")]
    assert llm.seen_messages[-1] == {"role": "user", "content": "Capital of France?"}
    assert stats.tokens == 4 and stats.total_s >= stats.first_token_s >= 0


async def test_failed_reply_leaves_history_unchanged():
    conversation = Conversation("system")
    conversation.commit("hi", "hello")
    with pytest.raises(RuntimeError):
        async for _ in stream_reply(FakeLLM(["a", "b", "c"], fail_after=2), conversation, "q"):
            pass
    assert conversation.turns == [("hi", "hello")]


async def test_stopped_reply_is_not_committed():
    conversation = Conversation("system")
    async with aclosing(stream_reply(FakeLLM(["a", "b", "c"]), conversation, "q")) as pieces:
        async for _ in pieces:
            break
    assert conversation.turns == []

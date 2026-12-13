"""Context carries across turns with the real model (Phase 4 criterion, in text form)."""

import pytest

from voiceagent.core.settings import Settings, enforce_offline

enforce_offline()

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(
        not (Settings().models_dir / "qwen3-4b-instruct-4bit" / "model.safetensors").exists(),
        reason="model weights not downloaded",
    ),
]


async def test_follow_up_question_uses_earlier_turn():
    from voiceagent.llm.conversation import Conversation
    from voiceagent.llm.engine import LLMEngine
    from voiceagent.llm.prompts import VOICE_SYSTEM_PROMPT
    from voiceagent.pipeline.responder import stream_reply

    settings = Settings(temperature=0.0)
    llm = LLMEngine(settings)
    conversation = Conversation(VOICE_SYSTEM_PROMPT)

    first = "".join(
        [p async for p in stream_reply(llm, conversation, "What is the capital of Japan?")]
    )
    assert "Tokyo" in first
    # "there" only makes sense if the model remembers the previous turn.
    second = "".join(
        [p async for p in stream_reply(llm, conversation, "What is a famous tower there?")]
    )
    assert "Tokyo" in second or "Skytree" in second, second
    assert len(conversation.turns) == 2
    # Spoken style: no markdown.
    assert not any(mark in first + second for mark in ("**", "#", "- "))

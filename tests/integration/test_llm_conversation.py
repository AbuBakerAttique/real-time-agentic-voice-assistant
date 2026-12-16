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


def test_prompt_cache_reuses_earlier_turns_and_gives_the_same_prediction():
    """After reuse, early stop, and a changed history, the model must predict the same
    as when it reads the whole prompt from scratch."""
    import mlx.core as mx

    from voiceagent.llm.conversation import Conversation
    from voiceagent.llm.engine import LLMEngine

    llm = LLMEngine(Settings(temperature=0.0))
    chat = Conversation("Answer in one short sentence.")

    def check(messages, expect_reuse: bool):
        prompt = llm.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=False
        )
        fresh = llm.model(mx.array([prompt]))[0, -1]
        cache, reused = llm._take_cache(prompt)
        assert (reused > 20) == expect_reuse
        assert cache[0].offset == reused
        cached = llm.model(mx.array([prompt[reused:]]), cache=cache)[0, -1]
        llm._keep_cache(cache, prompt)
        assert mx.argmax(fresh).item() == mx.argmax(cached).item()

    question = "What is the capital of Japan, and what is it known for?"
    reply = llm.generate(chat.messages_for(question))
    chat.commit(question, reply)
    check(chat.messages_for("Name a tower there."), expect_reuse=True)

    stream = llm.stream(chat.messages_for("Tell me a long story."))
    for _ in range(5):
        next(stream)
    stream.close()  # like an interruption
    check(chat.messages_for("Name a river there."), expect_reuse=True)

    check([{"role": "user", "content": "Something else entirely."}], expect_reuse=False)


def test_failed_generation_does_not_keep_the_cache(monkeypatch):
    import mlx_lm

    from voiceagent.llm.engine import LLMEngine

    llm = LLMEngine(Settings(temperature=0.0))
    messages = [{"role": "user", "content": "Say hello."}]
    llm.generate(messages)

    def broken(*args, **kwargs):
        raise RuntimeError("out of memory")
        yield

    with monkeypatch.context() as patch:
        patch.setattr(mlx_lm, "stream_generate", broken)
        with pytest.raises(RuntimeError):
            llm.generate(messages)
    assert llm._cache is None
    assert llm.generate(messages)


def test_warm_up_reads_the_system_prompt_for_the_first_turn():
    from voiceagent.llm.conversation import Conversation
    from voiceagent.llm.engine import LLMEngine
    from voiceagent.llm.prompts import VOICE_SYSTEM_PROMPT

    llm = LLMEngine(Settings(temperature=0.0))
    llm.warm_up(VOICE_SYSTEM_PROMPT)
    messages = Conversation(VOICE_SYSTEM_PROMPT).messages_for("What is the capital of Italy?")
    assert "Rome" in llm.generate(messages)
    assert llm.reused_tokens >= len(llm.tokenizer.encode(VOICE_SYSTEM_PROMPT))

"""Training text and inference text must match token for token."""

import pytest

from voiceagent.core.settings import Settings, enforce_offline
from voiceagent.llm.chat_template import use_project_template

enforce_offline()

MODEL_DIR = Settings().models_dir / "qwen3-4b-instruct-4bit"
pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(not MODEL_DIR.exists(), reason="Qwen3 model not downloaded"),
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Current date and time",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
CALL = {"type": "function", "function": {"name": "get_datetime", "arguments": {}}}

CHAT = [
    {"role": "system", "content": "You are a voice assistant."},
    {"role": "user", "content": "Hi there."},
    {"role": "assistant", "content": "Hello! How can I help?"},
    {"role": "user", "content": "What time is it?"},
    {"role": "assistant", "content": "", "tool_calls": [CALL]},
    {"role": "tool", "content": "12:00"},
    {"role": "assistant", "content": "It is noon."},
]
ASSISTANT_TURNS = [i for i, m in enumerate(CHAT) if m["role"] == "assistant"]


@pytest.fixture(scope="module")
def tokenizer():
    from mlx_lm.utils import load_tokenizer

    return use_project_template(load_tokenizer(MODEL_DIR))


def encode(tokenizer, messages, tools, **kwargs):
    return tokenizer.apply_chat_template(messages, tools=tools, return_dict=False, **kwargs)


@pytest.mark.parametrize("tools", [None, TOOLS], ids=["no-tools", "tools"])
@pytest.mark.parametrize("turn", ASSISTANT_TURNS)
def test_training_continues_exactly_where_inference_starts(tokenizer, turn, tools):
    prompt = encode(tokenizer, CHAT[:turn], tools, add_generation_prompt=True)
    training = encode(tokenizer, CHAT[: turn + 1], tools)
    assert training[: len(prompt)] == prompt

    # Checking the prefix is not enough: extra text could be inserted right after it.
    reply = CHAT[turn]["content"] or "<tool_call>"
    assert tokenizer.decode(training[len(prompt) :]).startswith(reply)


def test_no_think_block(tokenizer):
    text = encode(tokenizer, CHAT, TOOLS, tokenize=False)
    assert "<think>" not in text and "</think>" not in text


def test_tool_call_format(tokenizer):
    text = encode(tokenizer, CHAT, TOOLS, tokenize=False)
    assert '<tool_call>\n{"name": "get_datetime", "arguments": {}}\n</tool_call>' in text
    assert "<tool_response>\n12:00\n</tool_response>" in text


def test_mlx_training_targets_contain_only_the_answer(tokenizer):
    """With --mask-prompt, the tokens the model learns from must be just the reply."""
    from mlx_lm.tuner.datasets import ChatDataset

    dataset = ChatDataset([], tokenizer, mask_prompt=True)
    tokens, offset = dataset.process({"messages": CHAT, "tools": TOOLS})
    assert tokenizer.decode(tokens[offset:]) == "It is noon.<|im_end|>\n"

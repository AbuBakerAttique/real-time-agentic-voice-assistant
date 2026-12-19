"""The adapter can be switched off for one call and is back afterwards."""

import pytest

from voiceagent.core.settings import PROJECT_ROOT, Settings, enforce_offline

enforce_offline()

ADAPTER = PROJECT_ROOT / "models/adapters/v2/best"
BASE = Settings().models_dir / "qwen3-4b-instruct-4bit" / "model.safetensors"
pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(
        not (BASE.exists() and (ADAPTER / "adapters.safetensors").exists()),
        reason="model weights or adapter not available",
    ),
]


def test_without_adapter_the_original_model_answers():
    from voiceagent.llm.engine import LLMEngine

    messages = [{"role": "user", "content": "Explain how bread is made."}]
    options = {"max_tokens": 40, "temperature": 0.0}
    original = LLMEngine(Settings(llm_adapter=None)).generate(messages, **options)

    llm = LLMEngine(Settings(llm_adapter=ADAPTER))
    trained = llm.generate(messages, **options)
    cached = list(llm._cached_tokens)
    assert llm.generate(messages, adapter=False, **options) == original != trained
    assert llm._cached_tokens == cached

    # Also when the caller stops early.
    stream = llm.stream(messages, adapter=False, **options)
    next(stream)
    stream.close()
    assert all(layer.scale for layer in llm._lora)
    assert llm._cached_tokens == cached

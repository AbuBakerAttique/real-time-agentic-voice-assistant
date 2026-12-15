"""Each model must load and do its job with the network blocked."""

import socket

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

SENTENCE = "Please create a note about the meeting tomorrow."


@pytest.fixture(scope="module", autouse=True)
def no_network():
    """Any attempt by Python code to reach the network fails the test."""

    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", refuse)
        patch.setattr(socket.socket, "connect_ex", refuse)
        patch.setattr(socket, "getaddrinfo", refuse)
        yield


@pytest.fixture(scope="module")
def speech():
    """Kokoro speaks the sentence once; VAD and speech recognition then listen to it."""
    from voiceagent.audio.resample import resample
    from voiceagent.tts.kokoro import KokoroTTS

    tts = KokoroTTS()
    return resample(tts.synthesize(SENTENCE), tts.sample_rate, 16_000)


def test_network_is_really_blocked():
    with pytest.raises(RuntimeError, match="network"):
        socket.create_connection(("example.com", 80), timeout=1)


def test_tts_produces_audio(speech):
    assert len(speech) / 16_000 > 1.5
    assert 0.05 < abs(speech).max() <= 1.0


def test_vad_separates_speech_from_silence(speech):
    import numpy as np

    from voiceagent.vad.silero import SileroVAD

    vad = SileroVAD()
    assert max(vad.probabilities(speech)) > 0.8
    assert max(vad.probabilities(np.zeros(16_000, dtype=np.float32))) < 0.2


@pytest.mark.parametrize("model", ["parakeet-tdt-0.6b-v2", "whisper-small"])
def test_stt_hears_what_tts_said(speech, model):
    from voiceagent.stt import load_stt

    heard = load_stt(Settings(stt_model=model)).transcribe(speech).lower()
    assert "note" in heard and "meeting" in heard and "tomorrow" in heard


def test_llm_answers_and_calls_tools():
    from voiceagent.llm.engine import LLMEngine
    from voiceagent.llm.tool_calls import parse_tool_calls

    llm = LLMEngine()
    answer = llm.generate(
        [{"role": "user", "content": "What is the capital of France?"}], temperature=0
    )
    assert "Paris" in answer

    tool = {
        "type": "function",
        "function": {
            "name": "create_note",
            "description": "Save a note for the user",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    }
    reply = llm.generate([{"role": "user", "content": SENTENCE}], tools=[tool], temperature=0)
    calls = parse_tool_calls(reply)
    assert [c.name for c in calls] == ["create_note"], reply
    assert "meeting" in calls[0].arguments["text"].lower()


def test_embeddings_capture_meaning():
    from voiceagent.memory.embeddings import Embedder

    v = Embedder().embed(
        [
            "I prefer Python for my projects.",
            "Which programming language do I like?",
            "The weather is rainy today.",
        ]
    )
    assert v[0] @ v[1] > v[0] @ v[2]

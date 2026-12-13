"""Hallucination filter and conversion of Whisper's raw output (no model needed)."""

import pytest

from voiceagent.stt.filters import normalise, rejection_reason
from voiceagent.stt.whisper import Transcript, to_transcript


def transcript(text: str, no_speech: float = 0.05, logprob: float = -0.2) -> Transcript:
    return Transcript(text, no_speech, logprob, audio_s=2.0, processing_s=0.3)


def test_normalise():
    assert normalise("  Thank you!! ") == "thank you"
    assert normalise("What's 2+2?") == "what's"


@pytest.mark.parametrize("text", ["", "   ", "...", "?!"])
def test_empty_text_is_rejected(text):
    assert rejection_reason(transcript(text)) == "empty"


def test_confident_speech_is_kept():
    assert rejection_reason(transcript("What is the weather like tomorrow?")) is None


def test_no_speech_with_low_confidence_is_rejected():
    t = transcript("I'm going to the store", no_speech=0.8, logprob=-1.3)
    assert rejection_reason(t) == "no speech"


def test_no_speech_alone_is_not_enough():
    # Whisper's rule needs both signals; confident tokens override the no-speech score.
    assert rejection_reason(transcript("Set a timer", no_speech=0.8, logprob=-0.3)) is None


def test_unsure_stock_phrase_is_rejected():
    assert rejection_reason(transcript("Thank you.", no_speech=0.4)) == "stock phrase"
    assert rejection_reason(transcript("Thanks for watching!", logprob=-0.9)) == "stock phrase"


def test_confident_thank_you_is_kept():
    assert rejection_reason(transcript("Thank you.")) is None


def test_to_transcript_averages_segments():
    result = {
        "text": " Hello there. ",
        "segments": [
            {"no_speech_prob": 0.1, "avg_logprob": -0.2},
            {"no_speech_prob": 0.3, "avg_logprob": -0.4},
        ],
    }
    t = to_transcript(result, audio_s=2.0, processing_s=0.5)
    assert t.text == "Hello there."
    assert t.no_speech_prob == pytest.approx(0.2)
    assert t.avg_logprob == pytest.approx(-0.3)
    assert t.real_time_factor == pytest.approx(0.25)


def test_to_transcript_without_segments_means_silence():
    t = to_transcript({"text": "", "segments": []}, audio_s=1.0, processing_s=0.1)
    assert t.no_speech_prob == 1.0
    assert rejection_reason(t) == "empty"

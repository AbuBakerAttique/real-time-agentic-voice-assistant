"""Reject transcripts that are probably Whisper hallucinations.

Whisper was trained on subtitles, so on noise, breathing or silence it sometimes
"hears" stock phrases such as "Thank you." or "Thanks for watching!". The VAD already
blocks most non-speech, but a cough or a door can still pass it. Sending such text to
the LLM would make the assistant answer something the user never said.

Two rules:
1. Whisper's own rule: high no-speech probability together with low token confidence.
2. A known stock phrase is rejected only when Whisper is also unsure, because a user
   can really say "thank you".

The thresholds are first guesses, not tuned values. Phase 5 checks them on recordings.
"""

import re

from voiceagent.stt.whisper import Transcript

STOCK_PHRASES = {
    "thank you",
    "thanks",
    "thank you very much",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "subscribe",
    "bye",
    "you",
    "so",
    "okay",
}

NO_SPEECH = 0.6
LOW_LOGPROB = -1.0
UNSURE_NO_SPEECH = 0.3
UNSURE_LOGPROB = -0.7


def normalise(text: str) -> str:
    return " ".join(re.sub(r"[^a-z' ]", " ", text.lower()).split())


def rejection_reason(t: Transcript) -> str | None:
    """Why the transcript should be ignored, or None if it should be used."""
    words = normalise(t.text)
    if not words:
        return "empty"
    if t.no_speech_prob > NO_SPEECH and t.avg_logprob < LOW_LOGPROB:
        return "no speech"
    if words in STOCK_PHRASES and (
        t.no_speech_prob > UNSURE_NO_SPEECH or t.avg_logprob < UNSURE_LOGPROB
    ):
        return "stock phrase"
    return None

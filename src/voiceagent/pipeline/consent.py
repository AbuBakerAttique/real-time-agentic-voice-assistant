"""Decide whether a spoken answer is a yes.

Code decides this, not the LLM: the LLM proposed the action, so it must not also approve it.
The two mistakes are not equal. A missed yes costs a repeat, a false yes does something the user
did not want. So a single "no" word is enough to refuse, but a yes must be nothing but a yes.
"""

from voiceagent.stt.filters import normalise

NO = {"no", "nope", "nah", "not", "don't", "dont", "never", "stop", "cancel", "wait"}
YES = {"yes", "yeah", "yep", "yup", "sure", "okay", "ok"}
# May follow a yes without changing it: "yes please, save it".
HARMLESS = {"please", "save", "it", "do", "that", "this", "the", "note", "go", "ahead", "thanks",
            "thank", "you"}  # fmt: skip


def parse_consent(text: str) -> bool | None:
    """True for a clear yes, False for a no, None if it is unclear."""
    words = normalise(text.replace("’", "'")).split()
    if not words:
        return None
    if NO & set(words):
        return False
    if words[0] in YES and set(words) <= YES | HARMLESS:
        return True
    return None  # for example "yes but change it to Monday"

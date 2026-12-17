import pytest

from voiceagent.pipeline.consent import parse_consent


@pytest.mark.parametrize(
    "text", ["Yes.", "yes please", "Yeah, save it.", "Okay, go ahead.", "Sure"]
)
def test_clear_yes(text):
    assert parse_consent(text) is True


@pytest.mark.parametrize(
    "text", ["No.", "No, thanks", "Yes, no, wait", "Don’t save it", "Please do not", "Cancel"]
)
def test_any_no_wins(text):
    assert parse_consent(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "",
        "...",
        "Yes but change it to Monday",
        "Yesterday",
        "What?",
        "Save it",
        "I said yes",
        "Know",
    ],
)
def test_everything_else_is_unclear(text):
    assert parse_consent(text) is None

"""End-of-turn logic, driven by made-up speech probabilities (no model needed).

With 16 kHz and 512-sample frames, one frame is 32 ms.
"""

import numpy as np
import pytest

from voiceagent.vad.endpointer import Discarded, Endpointer, SpeechStarted, Utterance

N = 512


def run(endpointer: Endpointer, probabilities: list[float]) -> list:
    """Push one frame per probability. Frame i is filled with the value i, so tests can
    see exactly which frames ended up in an utterance."""
    events = []
    for i, p in enumerate(probabilities):
        event = endpointer.push(np.full(N, i, dtype=np.float32), p)
        if event is not None:
            events.append(event)
    return events


def frame_ids(utterance: Utterance) -> list[int]:
    return [int(v) for v in utterance.audio[::N]]


@pytest.fixture
def ep() -> Endpointer:
    # end after 7 silent frames (224 ms), at least 8 speech frames, 3 frames of pre-roll
    return Endpointer(end_silence_ms=224, min_speech_ms=256, pre_roll_ms=96, tail_ms=64)


def test_silence_never_triggers(ep):
    assert run(ep, [0.02] * 2000) == []


def test_speech_then_silence_gives_one_utterance(ep):
    probs = [0.0] * 10 + [0.9] * 20 + [0.0] * 10
    events = run(ep, probs)
    assert isinstance(events[0], SpeechStarted)
    assert isinstance(events[1], Utterance) and len(events) == 2
    ids = frame_ids(events[1])
    # 3 frames of pre-roll before the first speech frame (10), speech 10..29,
    # then a 2-frame tail; the rest of the silence is trimmed.
    assert ids == list(range(7, 32))
    assert not events[1].forced


def test_utterance_ends_after_end_silence(ep):
    probs = [0.9] * 10 + [0.0] * 6
    assert len(run(ep, probs)) == 1  # 6 silent frames: still speaking
    assert ep.speaking
    assert isinstance(ep.push(np.zeros(N, np.float32), 0.0), Utterance)  # 7th ends it


def test_short_pause_does_not_split_the_turn(ep):
    probs = [0.9] * 10 + [0.0] * 5 + [0.9] * 10 + [0.0] * 10
    events = run(ep, probs)
    assert [type(e) for e in events] == [SpeechStarted, Utterance]


def test_hysteresis_keeps_turn_open_between_thresholds(ep):
    # 0.4 is below the start threshold (0.5) but above the stop threshold (0.35)
    probs = [0.9] * 10 + [0.4] * 30 + [0.0] * 10
    events = run(ep, probs)
    assert [type(e) for e in events] == [SpeechStarted, Utterance]
    assert len(frame_ids(events[1])) == 10 + 30 + 2


def test_hesitant_level_does_not_start_a_turn(ep):
    assert run(ep, [0.4] * 100) == []


def test_click_is_discarded(ep):
    events = run(ep, [0.0] * 5 + [0.9] * 2 + [0.0] * 10)
    assert [type(e) for e in events] == [SpeechStarted, Discarded]
    assert events[1].speech_ms == pytest.approx(64)


def test_long_speech_is_cut_at_max_length():
    ep = Endpointer(max_utterance_s=1.0, pre_roll_ms=0)
    events = run(ep, [0.9] * 70)
    assert isinstance(events[1], Utterance) and events[1].forced
    assert events[1].duration_s == pytest.approx(round(1000 / 32) * 0.032)
    # speech continues, so a new turn starts right away
    assert isinstance(events[2], SpeechStarted)


def test_state_resets_between_turns(ep):
    probs = ([0.0] * 10 + [0.9] * 20 + [0.0] * 10) * 2
    utterances = [e for e in run(ep, probs) if isinstance(e, Utterance)]
    assert len(utterances) == 2
    assert frame_ids(utterances[1]) == list(range(47, 72))

"""Microphone -> Silero VAD -> endpointer, as an async stream of turn events."""

from collections.abc import AsyncIterator, Callable

from voiceagent.audio.microphone import Microphone
from voiceagent.vad.endpointer import Endpointer, Event
from voiceagent.vad.silero import SileroVAD


async def detect_turns(
    mic: Microphone,
    vad: SileroVAD,
    endpointer: Endpointer,
    on_frame: Callable[[float, bool], None] | None = None,
) -> AsyncIterator[Event]:
    """Yield SpeechStarted, Utterance and Discarded events.

    Silero takes under 1 ms per 32 ms frame on the CPU, so it runs inline on the event
    loop. `on_frame(probability, speaking)` is for live displays.
    """
    async for frame in mic:
        probability = vad.probability(frame)
        event = endpointer.push(frame, probability)
        if on_frame is not None:
            on_frame(probability, endpointer.speaking)
        if event is not None:
            yield event

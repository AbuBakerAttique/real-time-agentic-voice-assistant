"""End-of-turn detection: turn per-frame speech probabilities into whole utterances.

Silero only says "how likely is this 32 ms frame to be speech". The endpointer decides
when the user started and stopped talking:

- Start: the first frame at or above `threshold`. The `pre_roll_ms` of audio before it
  is kept, because Silero reacts a little late and the first consonant would be cut off.
- Hysteresis: once speaking, a frame only counts as silence below `threshold - 0.15`
  (the same offset Silero's own VADIterator uses). Without it, a probability hovering
  around 0.5 would start and stop the turn many times.
- End: `end_silence_ms` of continuous silence. Shorter cuts people off at natural
  pauses; longer makes the assistant feel slow. This is the main latency trade-off.
- Too short: if the voiced part is under `min_speech_ms`, it was a click, a cough or a
  "hm", and it is discarded instead of being sent to Whisper.
- Too long: at `max_utterance_s` the turn is ended anyway, to bound memory and latency.

The class is pure logic with no model inside, so it is tested with made-up probabilities.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from voiceagent.core.settings import Settings


@dataclass(frozen=True)
class SpeechStarted:
    pass


@dataclass(frozen=True)
class Utterance:
    audio: np.ndarray
    sample_rate: int
    forced: bool = False  # ended by max_utterance_s rather than by silence

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sample_rate


@dataclass(frozen=True)
class Discarded:
    speech_ms: float


Event = SpeechStarted | Utterance | Discarded


class Endpointer:
    def __init__(
        self,
        sample_rate: int = 16_000,
        frame_size: int = 512,
        threshold: float = 0.5,
        end_silence_ms: int = 700,
        min_speech_ms: int = 250,
        pre_roll_ms: int = 300,
        max_utterance_s: float = 30.0,
        tail_ms: int = 100,
    ):
        self.sample_rate = sample_rate
        self.frame_ms = 1000 * frame_size / sample_rate
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01)
        self.end_frames = self._frames(end_silence_ms)
        self.min_speech_frames = self._frames(min_speech_ms)
        self.max_frames = self._frames(max_utterance_s * 1000)
        self.tail_frames = self._frames(tail_ms)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=round(pre_roll_ms / self.frame_ms))
        self._reset()

    @classmethod
    def from_settings(cls, settings: Settings, frame_size: int = 512) -> "Endpointer":
        return cls(
            frame_size=frame_size,
            threshold=settings.vad_threshold,
            end_silence_ms=settings.end_silence_ms,
            min_speech_ms=settings.min_speech_ms,
            pre_roll_ms=settings.pre_roll_ms,
            max_utterance_s=settings.max_utterance_s,
        )

    def _frames(self, ms: float) -> int:
        return max(1, round(ms / self.frame_ms))

    def reset(self) -> None:
        """Forget everything, including the pre-roll (e.g. after the assistant spoke)."""
        self._pre_roll.clear()
        self._reset()

    def _reset(self) -> None:
        self.speaking = False
        self._frames_buf: list[np.ndarray] = []
        self._pre_roll_len = 0
        self._last_voiced = 0  # index in _frames_buf of the last non-silent frame
        self._silence = 0
        self._voiced = 0

    @property
    def voiced_ms(self) -> float:
        """How much speech the current, unfinished utterance has so far."""
        return self._voiced * self.frame_ms

    @property
    def audio_so_far(self) -> np.ndarray:
        """The unfinished utterance without its pre-roll."""
        frames = self._frames_buf[self._pre_roll_len :]
        return np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)

    def push(self, frame: np.ndarray, probability: float) -> Event | None:
        if not self.speaking:
            if probability >= self.threshold:
                self.speaking = True
                self._frames_buf = [*self._pre_roll, frame]
                self._pre_roll_len = len(self._pre_roll)
                self._last_voiced = len(self._frames_buf) - 1
                self._pre_roll.clear()
                self._voiced = 1
                return SpeechStarted()
            self._pre_roll.append(frame)
            return None

        self._frames_buf.append(frame)
        if probability >= self.neg_threshold:
            self._silence = 0
            self._voiced += 1
            self._last_voiced = len(self._frames_buf) - 1
        else:
            self._silence += 1

        if self._silence >= self.end_frames:
            return self._finish(forced=False)
        if len(self._frames_buf) - self._pre_roll_len >= self.max_frames:
            return self._finish(forced=True)
        return None

    def _finish(self, forced: bool) -> Event:
        speech_frames = self._last_voiced - self._pre_roll_len + 1
        # Drop most of the trailing silence: it only adds latency, and Whisper tends to
        # invent words ("Thank you.") in long silent stretches.
        end = min(self._last_voiced + 1 + self.tail_frames, len(self._frames_buf))
        audio = np.concatenate(self._frames_buf[:end])
        self._reset()
        if speech_frames < self.min_speech_frames:
            return Discarded(speech_ms=speech_frames * self.frame_ms)
        return Utterance(audio=audio, sample_rate=self.sample_rate, forced=forced)

"""Ignore voices that are much quieter than the person using the assistant.

The VAD answers "is this speech?", not "is it meant for me?". In a cafe it passes on the
conversation at the next table, and Parakeet transcribes it faithfully. The user is
normally much closer to the microphone, so their voice is much louder.

The gate learns the user's level from the turns that were answered: the reference is the
80th percentile of the last five. A turn more than `margin_db` below it is ignored. The
percentile leans towards the loudest turns, so if a background voice is answered first,
the user's first real turn already raises the bar above it.

Limits: before the first answered turn there is nothing to compare with, and a loud voice
nearby still passes. If the user is ignored (they moved away, or speak softly), speaking
up once gets through.
"""

from collections import deque

import numpy as np

FRAME = 512  # 32 ms at 16 kHz


def speech_level(audio: np.ndarray) -> float:
    """Loudness of the louder parts (90th percentile frame), in dB below full scale.

    A plain average would depend on how many pauses the utterance contains.
    """
    usable = len(audio) // FRAME * FRAME
    frames = audio[:usable].reshape(-1, FRAME) if usable else audio[None, :]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return float(20 * np.log10(max(np.percentile(rms, 90), 1e-6)))


class LoudnessGate:
    def __init__(self, margin_db: float, remember: int = 5):
        self.margin_db = margin_db
        self._levels: deque[float] = deque(maxlen=remember)

    @property
    def reference(self) -> float | None:
        return float(np.percentile(self._levels, 80)) if self._levels else None

    def too_quiet(self, level: float) -> bool:
        reference = self.reference
        return self.margin_db > 0 and reference is not None and level < reference - self.margin_db

    def learn(self, level: float) -> None:
        """Call with the level of every turn that was answered."""
        self._levels.append(level)

"""Microphone and speaker of the browser, with the same interface as the local ones.

The browser is used for its echo cancellation: it knows what it is playing and subtracts that
from the microphone, so interrupting can work through loudspeakers.

Audio travels as 16-bit samples in binary messages, everything else as JSON:

  browser -> server  512 samples at 16 kHz, 32 ms       {"type": "played", "stops": 0, "samples": 1}
  server -> browser  one spoken sentence                {"type": "stop"}

Only the browser knows how much has really been played, so it reports that about 20 times a
second. `stops` counts the stop messages it has seen. Reports from before the last stop are old.
"""

import asyncio

import numpy as np

FRAME_SIZE = 512
MAX_QUEUED_FRAMES = 64  # about 2 s


class Disconnected(Exception):
    pass


class BrowserMicrophone:
    def __init__(self):
        self._queue: asyncio.Queue[np.ndarray | None] = asyncio.Queue()
        self.dropped_frames = 0

    def receive(self, data: bytes) -> None:
        if len(data) != FRAME_SIZE * 2:
            raise ValueError(f"expected {FRAME_SIZE} samples, got {len(data)} bytes")
        if self._queue.qsize() >= MAX_QUEUED_FRAMES:
            self._queue.get_nowait()
            self.dropped_frames += 1
        self._queue.put_nowait(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768)

    def close(self) -> None:
        self._queue.put_nowait(None)

    def __aiter__(self) -> "BrowserMicrophone":
        return self

    async def __anext__(self) -> np.ndarray:
        frame = await self._queue.get()
        if frame is None:
            raise StopAsyncIteration
        return frame


class BrowserSpeaker:
    def __init__(self, send):
        """`send` takes bytes or a dict and must return at once and keep the order."""
        self._send = send
        self._stops = 0
        self._before = 0  # samples played before the last stop
        self._queued = 0  # since the last stop
        self._played = 0  # since the last stop
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def played_samples(self) -> int:
        return self._before + self._played

    @property
    def busy(self) -> bool:
        return not self._idle.is_set()

    def play(self, audio: np.ndarray) -> None:
        if len(audio) == 0:
            return
        self._queued += len(audio)
        self._idle.clear()
        self._send((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())

    def stop(self) -> None:
        self._stops += 1
        self._before += self._played
        self._queued = self._played = 0
        self._idle.set()
        self._send({"type": "stop"})

    def report(self, stops: int, samples: int) -> None:
        """The browser has played this much since its latest stop."""
        if stops != self._stops:
            return
        self._played = min(max(self._played, samples), self._queued)
        if self._played == self._queued:
            self._idle.set()

    async def drained(self) -> None:
        await self._idle.wait()

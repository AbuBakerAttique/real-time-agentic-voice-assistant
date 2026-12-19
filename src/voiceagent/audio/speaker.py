"""Speaker playback from a queue of audio chunks.

The output stream stays open for the whole session. PortAudio calls `_callback` on
its audio thread whenever the sound card needs the next block; the callback copies
samples from the queued chunks and plays silence when the queue is empty. Keeping the
stream open avoids the delay and click of opening a device for every sentence.

`stop()` drops everything not yet played. Barge-in (Phase 13) will use it, together
with `played_samples`, to know how much of the reply the user actually heard.
"""

import asyncio
import contextlib
import threading
from collections import deque

import numpy as np
import sounddevice as sd


class Speaker:
    def __init__(self, sample_rate: int = 24_000, device: int | str | None = None):
        self.sample_rate = sample_rate
        self.device = device
        self.played_samples = 0
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0  # samples of _chunks[0] already played
        self._lock = threading.Lock()
        self._idle = asyncio.Event()
        self._idle.set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream: sd.OutputStream | None = None

    async def __aenter__(self) -> "Speaker":
        self._loop = asyncio.get_running_loop()
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
            latency="low",
            callback=self._callback,
        )
        self._stream.start()
        return self

    async def __aexit__(self, *exc) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    @property
    def is_loudspeaker(self) -> bool:
        """True for the speakers of the computer, which its microphone hears. Other devices are
        not recognised: a monitor with speakers looks like any other output."""
        return "speaker" in sd.query_devices(self.device, "output")["name"].lower()

    @property
    def busy(self) -> bool:
        return not self._idle.is_set()

    def play(self, audio: np.ndarray) -> None:
        """Queue mono float32 audio at `sample_rate`. Returns at once."""
        if len(audio) == 0:
            return
        with self._lock:
            self._chunks.append(np.asarray(audio, dtype=np.float32))
            self._idle.clear()

    def stop(self) -> None:
        """Drop all audio that has not been played yet."""
        with self._lock:
            self._chunks.clear()
            self._offset = 0
        self._idle.set()

    async def drained(self) -> None:
        """Wait until everything queued so far has been played."""
        await self._idle.wait()
        # The last block has been handed to the sound card but is still in its buffer.
        if self._stream is not None:
            await asyncio.sleep(self._stream.latency)

    def _callback(self, outdata: np.ndarray, frames: int, time, status) -> None:
        # Runs on the PortAudio thread: no allocation-heavy work, no asyncio calls
        # except the thread-safe handover below.
        out = outdata[:, 0]
        filled = 0
        with self._lock:
            while filled < frames and self._chunks:
                chunk = self._chunks[0]
                n = min(frames - filled, len(chunk) - self._offset)
                out[filled : filled + n] = chunk[self._offset : self._offset + n]
                filled += n
                self._offset += n
                if self._offset == len(chunk):
                    self._chunks.popleft()
                    self._offset = 0
            empty = not self._chunks
        out[filled:] = 0.0
        self.played_samples += filled
        if empty and filled and self._loop is not None:
            # RuntimeError: the event loop is already closed during shutdown.
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._mark_idle_if_empty)

    def _mark_idle_if_empty(self) -> None:
        # Runs on the event loop. Check again: play() may have queued more meanwhile.
        with self._lock:
            if not self._chunks:
                self._idle.set()

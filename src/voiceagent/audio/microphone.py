"""Microphone capture as an async stream of fixed-size frames.

PortAudio calls `_callback` on its own audio thread every `frame_size` samples. The
callback must return quickly and must not touch asyncio objects directly, so it copies
the frame and hands it to the event loop with `call_soon_threadsafe`. Consumers read
frames with `async for frame in mic`.

If the consumer falls behind, the oldest frames are dropped and counted. Dropping is
better than an ever-growing delay between the user speaking and the assistant hearing it.
"""

import asyncio
import contextlib
import logging

import numpy as np
import sounddevice as sd

log = logging.getLogger(__name__)


class Microphone:
    def __init__(
        self,
        sample_rate: int = 16_000,
        frame_size: int = 512,
        device: int | str | None = None,
        max_queued_frames: int = 64,  # about 2 s at 16 kHz and 512 samples a frame
    ):
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.device = device
        self.max_queued_frames = max_queued_frames
        self.dropped_frames = 0
        self.overflows = 0
        self.frames = 0
        self.peak = 0.0
        self._queue: asyncio.Queue[np.ndarray] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream: sd.InputStream | None = None

    async def __aenter__(self) -> "Microphone":
        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue()
        # CoreAudio converts from the device's native rate (usually 48 kHz) to 16 kHz.
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.frame_size,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()
        return self

    async def __aexit__(self, *exc) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __aiter__(self) -> "Microphone":
        return self

    async def __anext__(self) -> np.ndarray:
        if self._queue is None:
            raise RuntimeError("use 'async with Microphone() as mic' before reading frames")
        return await self._queue.get()

    def _callback(self, indata: np.ndarray, frames: int, time, status: sd.CallbackFlags) -> None:
        # Runs on the PortAudio thread.
        if status.input_overflow:
            self.overflows += 1
        frame = indata[:, 0].copy()
        # RuntimeError: the event loop is already closed during shutdown.
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._put, frame)

    def _put(self, frame: np.ndarray) -> None:
        # Runs on the event loop thread.
        if self._queue.qsize() >= self.max_queued_frames:
            self._queue.get_nowait()
            self.dropped_frames += 1
            if self.dropped_frames == 1:
                log.warning("Audio consumer is too slow; dropping old microphone frames")
        self._queue.put_nowait(frame)
        self.frames += 1
        self.peak = max(self.peak, float(np.abs(frame).max()))
        if self.frames == 32 and self.peak == 0.0:  # one second of exact zeros
            log.warning(
                "The microphone gives only exact zeros. macOS has probably blocked it: "
                "System Settings > Privacy & Security > Microphone, allow your terminal "
                "or VS Code, then restart it."
            )

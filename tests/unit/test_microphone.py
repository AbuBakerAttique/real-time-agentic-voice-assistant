"""Thread-to-event-loop handover in Microphone, without opening a real audio device."""

import asyncio
import threading

import numpy as np
import sounddevice as sd

from voiceagent.audio.microphone import Microphone


def make_mic(max_queued_frames: int = 64) -> Microphone:
    mic = Microphone(max_queued_frames=max_queued_frames)
    mic._loop = asyncio.get_running_loop()
    mic._queue = asyncio.Queue()
    return mic


def block(value: float) -> np.ndarray:
    return np.full((512, 1), value, dtype=np.float32)


async def test_frames_from_audio_thread_arrive_in_order():
    mic = make_mic()

    def audio_thread():
        for i in range(10):
            mic._callback(block(i), 512, None, sd.CallbackFlags())

    thread = threading.Thread(target=audio_thread)
    thread.start()
    thread.join()
    frames = [await asyncio.wait_for(anext(mic), 1) for _ in range(10)]
    assert [f[0] for f in frames] == list(range(10))
    assert frames[0].shape == (512,)


async def test_callback_copies_the_buffer():
    mic = make_mic()
    data = block(1.0)
    mic._callback(data, 512, None, sd.CallbackFlags())
    data[:] = 9.0  # PortAudio reuses its buffer
    await asyncio.sleep(0)
    assert (await anext(mic))[0] == 1.0


async def test_slow_consumer_drops_oldest_frames():
    mic = make_mic(max_queued_frames=4)
    for i in range(6):
        mic._put(np.full(512, i, dtype=np.float32))
    assert mic.dropped_frames == 2
    assert [(await anext(mic))[0] for _ in range(4)] == [2, 3, 4, 5]


async def test_one_second_of_zeros_warns_about_permission(caplog):
    mic = make_mic()
    for _ in range(32):
        mic._put(np.zeros(512, dtype=np.float32))
    assert "blocked" in caplog.text


async def test_real_audio_does_not_warn(caplog):
    mic = make_mic()
    for _ in range(32):
        mic._put(np.full(512, 0.01, dtype=np.float32))
    assert "blocked" not in caplog.text

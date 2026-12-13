"""Speaker queue logic, by calling the audio callback directly (no sound card)."""

import asyncio

import numpy as np

from voiceagent.audio.speaker import Speaker


def pull(speaker: Speaker, frames: int) -> np.ndarray:
    out = np.full((frames, 1), 9.0, dtype=np.float32)
    speaker._callback(out, frames, None, None)
    return out[:, 0]


async def make_speaker() -> Speaker:
    speaker = Speaker()
    speaker._loop = asyncio.get_running_loop()
    return speaker


async def test_chunks_play_in_order_across_blocks_then_silence():
    speaker = await make_speaker()
    speaker.play(np.array([1, 2, 3], dtype=np.float32))
    speaker.play(np.array([4, 5], dtype=np.float32))
    assert speaker.busy
    assert pull(speaker, 4).tolist() == [1, 2, 3, 4]
    assert pull(speaker, 4).tolist() == [5, 0, 0, 0]
    assert speaker.played_samples == 5


async def test_drained_after_last_sample_is_played():
    speaker = await make_speaker()
    speaker.play(np.ones(10, dtype=np.float32))
    pull(speaker, 4)
    await asyncio.sleep(0)
    assert speaker.busy
    pull(speaker, 8)
    await asyncio.wait_for(speaker.drained(), 1)
    assert not speaker.busy


async def test_play_after_idle_scheduled_keeps_busy():
    speaker = await make_speaker()
    speaker.play(np.ones(4, dtype=np.float32))
    pull(speaker, 4)  # schedules "mark idle" on the loop
    speaker.play(np.ones(4, dtype=np.float32))  # but more audio arrives first
    await asyncio.sleep(0)
    assert speaker.busy


async def test_stop_drops_unplayed_audio():
    speaker = await make_speaker()
    speaker.play(np.ones(100, dtype=np.float32))
    pull(speaker, 10)
    speaker.stop()
    assert not speaker.busy
    assert pull(speaker, 4).tolist() == [0, 0, 0, 0]
    assert speaker.played_samples == 10

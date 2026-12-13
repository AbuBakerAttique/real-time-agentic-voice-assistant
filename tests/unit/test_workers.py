"""The bridge between the MLX worker thread and asyncio."""

import threading
from contextlib import aclosing

import pytest

from voiceagent.core.workers import run_mlx, stream_mlx


async def test_items_arrive_in_order_from_the_worker_thread():
    threads = set()

    def numbers():
        for i in range(5):
            threads.add(threading.current_thread().name)
            yield i

    assert [i async for i in stream_mlx(numbers)] == [0, 1, 2, 3, 4]
    assert all(name.startswith("mlx") for name in threads)


async def test_errors_reach_the_consumer():
    def broken():
        yield 1
        raise ValueError("model crashed")

    received = []
    with pytest.raises(ValueError, match="model crashed"):
        async for item in stream_mlx(broken):
            received.append(item)
    assert received == [1]


async def test_stopping_early_stops_the_worker():
    produced = []
    release = threading.Event()

    def endless():
        i = 0
        while True:
            produced.append(i)
            yield i
            i += 1
            release.wait(0.001)

    async with aclosing(stream_mlx(endless)) as items:
        async for item in items:
            if item == 3:
                break
    count = len(produced)
    # The worker has finished, so the next job can run and nothing more is produced.
    assert await run_mlx(lambda: "free") == "free"
    assert len(produced) == count

"""Worker threads for MLX (GPU) work.

Speech to text, the LLM and Kokoro block for tens to hundreds of milliseconds. Run on the
event loop, they would stop the microphone from being read, so they run on worker
threads instead:

- "mlx": speech to text and the LLM. They never need to run at the same time.
- "tts": Kokoro, so it can speak sentence 1 while the LLM still writes sentence 2.

Measured once on the M4 Pro (2026-12-13): side by side, the LLM slowed from 1.30 s to
1.6 s for 114 tokens and Kokoro from 0.15 s to 0.30 s per sentence, with no errors and
identical output. The overlap still gets the first audio out much earlier.
"""

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial

_mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
_tts_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")


async def run_mlx[T](fn: Callable[..., T], *args, **kwargs) -> T:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_mlx_executor, partial(fn, *args, **kwargs))


async def run_tts[T](fn: Callable[..., T], *args, **kwargs) -> T:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_tts_executor, partial(fn, *args, **kwargs))


class _Failed:
    def __init__(self, error: BaseException):
        self.error = error


_DONE = object()


async def stream_mlx[T](make_iterator: Callable[[], Iterator[T]]) -> AsyncIterator[T]:
    """Run a blocking generator (such as LLM token streaming) on the MLX thread and
    yield its items here as they are produced.

    Closing the async generator early (break, cancellation, later barge-in) sets a stop
    flag that the worker checks between items, then waits for the worker to finish, so
    the GPU is free before the next job starts. Use it inside `contextlib.aclosing` so
    the clean-up runs immediately rather than at garbage collection.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()

    def send(item) -> None:
        with contextlib.suppress(RuntimeError):  # event loop closed during shutdown
            loop.call_soon_threadsafe(queue.put_nowait, item)

    def produce() -> None:
        try:
            with contextlib.closing(make_iterator()) as items:
                for item in items:
                    if stop.is_set():
                        return
                    send(item)
        except BaseException as error:
            send(_Failed(error))
        else:
            send(_DONE)

    worker = loop.run_in_executor(_mlx_executor, produce)
    try:
        while True:
            item = await queue.get()
            if item is _DONE:
                return
            if isinstance(item, _Failed):
                raise item.error
            yield item
    finally:
        stop.set()
        await worker

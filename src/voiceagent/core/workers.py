"""One worker thread for all MLX (GPU) work.

Whisper, the LLM and Kokoro block for hundreds of milliseconds. Run on the event loop,
they would stop the microphone from being read. Each call therefore goes to a worker
thread. There is exactly one: the GPU runs one model at a time anyway, and a single
thread keeps MLX's per-thread streams and caches in one place.
"""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial

_mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


async def run_mlx[T](fn: Callable[..., T], *args, **kwargs) -> T:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_mlx_executor, partial(fn, *args, **kwargs))

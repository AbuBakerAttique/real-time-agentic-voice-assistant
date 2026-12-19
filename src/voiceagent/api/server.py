"""Serves the page and runs one conversation over a WebSocket.

A web server on this computer can be reached by every page open in any browser, so:

- It listens on 127.0.0.1 only. Other computers cannot connect.
- The `Origin` of the WebSocket must be our own page. Browsers always send it and pages cannot
  change it, so another website cannot talk to the assistant or listen to it. The same holds for
  every request that deletes something.
- The `Host` must be this computer. Otherwise a website could point its own name at 127.0.0.1.
- The page may load nothing from elsewhere (Content-Security-Policy).

The models can serve one conversation at a time, so a second connection is refused.
"""

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable, Iterable
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from voiceagent.api.audio import BrowserMicrophone, BrowserSpeaker, Disconnected
from voiceagent.api.pages import Page
from voiceagent.pipeline.assistant import VoiceAssistant

log = logging.getLogger(__name__)

HOST = "127.0.0.1"
STATIC = Path(__file__).parent / "static"
FILES = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/audio.js": ("audio.js", "text/javascript"),
    "/page.js": ("page.js", "text/javascript"),
    "/views.js": ("views.js", "text/javascript"),
    "/charts.js": ("charts.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}
HEADERS = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}
BUSY, NOT_ALLOWED, BAD_MESSAGE = 4000, 4403, 1003

Send = Callable[[dict | bytes], None]
# Builds the assistant for one conversation, from a speaker and a way to send it messages.
MakeAssistant = Callable[[BrowserSpeaker, Send], VoiceAssistant]


def create_app(
    port: int, make_assistant: MakeAssistant, vad, make_endpointer, pages: Iterable[Page] = ()
) -> Starlette:
    origins = {f"http://{host}:{port}" for host in (HOST, "localhost")}
    in_use = asyncio.Lock()

    def page(path: str) -> Route:
        name, media_type = FILES[path]

        async def respond(request):
            return FileResponse(STATIC / name, media_type=media_type, headers=HEADERS)

        return Route(path, respond)

    def data(page: Page) -> Route:
        async def respond(request: Request) -> Response:
            # Any website can send a request here; only reading the answer is blocked.
            if page.method != "GET" and request.headers.get("origin") not in origins:
                return Response(status_code=403)
            # On a thread, because it reads files while someone may be talking.
            answer = await asyncio.to_thread(page.answer, **request.path_params)
            return JSONResponse(answer, 404 if answer is None else 200, HEADERS)

        return Route(page.path, respond, methods=[page.method])

    async def talk(socket: WebSocket) -> None:
        if socket.headers.get("origin") not in origins:
            await socket.close(NOT_ALLOWED)  # before accepting: the browser gets a plain 403
            return
        await socket.accept()
        if in_use.locked():
            await socket.close(BUSY, "The assistant is already in use in another window.")
            return
        async with in_use:
            await converse(socket, make_assistant, vad, make_endpointer())

    return Starlette(
        routes=[*map(page, FILES), *map(data, pages), WebSocketRoute("/ws", talk)],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=[HOST, "localhost"])],
    )


async def converse(socket: WebSocket, make_assistant: MakeAssistant, vad, endpointer) -> None:
    outbox: asyncio.Queue[dict | bytes] = asyncio.Queue()
    mic, speaker = BrowserMicrophone(), BrowserSpeaker(outbox.put_nowait)
    assistant = make_assistant(speaker, outbox.put_nowait)
    vad.reset()

    async def receive() -> None:
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                raise Disconnected
            if data := message.get("bytes"):
                mic.receive(data)
            elif text := message.get("text"):
                message = json.loads(text)
                if message["type"] == "played":
                    speaker.report(int(message["stops"]), int(message["samples"]))
                elif message["type"] == "answer":
                    assistant.answer(int(message["number"]), message["yes"] is True)
                else:
                    raise ValueError("unknown message")

    async def send() -> None:
        while True:
            message = await outbox.get()
            if isinstance(message, bytes):
                await socket.send_bytes(message)
            else:
                await socket.send_json(message)

    # Each of the three runs until it fails or the browser leaves; then all of them end.
    tasks = [
        asyncio.create_task(t) for t in (receive(), send(), assistant.run(mic, vad, endpointer))
    ]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        # Also waits until the models are free for the next conversation.
        results = await asyncio.gather(*tasks, return_exceptions=True)
    gone = (Disconnected, WebSocketDisconnect, asyncio.CancelledError)
    errors = [r for r in results if isinstance(r, Exception) and not isinstance(r, gone)]
    if errors and not any(isinstance(r, Disconnected) for r in results):
        bad_message = isinstance(errors[0], (ValueError, KeyError, TypeError))
        log.error("The conversation ended: %s", errors[0], exc_info=errors[0])
        with contextlib.suppress(Exception):
            await socket.close(BAD_MESSAGE if bad_message else 1011)


async def serve(app: Starlette, port: int) -> None:
    """Run until Ctrl+C."""
    import uvicorn

    await uvicorn.Server(
        uvicorn.Config(
            app,
            host=HOST,
            port=port,
            log_level="warning",
            ws_max_size=16_384,  # the browser sends 1 KB at a time
            timeout_graceful_shutdown=5,
        )
    ).serve()

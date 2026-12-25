# Copyright 2026 STARGA, Inc.
"""Rules that every HTTP door shares: which name it answers to, and how much of itself it gives one peer.

**Name rule.** A loopback door that asks for no credential serves a request
only when ``Host`` is its own loopback name and port, and ``Origin``, when a
browser sends one, is that same address. The peer address alone does not show
this: a browser on this machine is a loopback peer for every page it opens.

**Limits.** A door waits :data:`PEER_TIMEOUT_SECS` for the next bytes of a
peer, holds :data:`MAX_CONNECTIONS` connections and takes
:data:`MAX_BODY_BYTES` of body.

The two ASGI classes carry the rules to the FastAPI and MCP applications.
They import nothing of either framework, so a door without the extras can use
the plain functions. Standard library only.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Awaitable, Callable, MutableMapping
from socketserver import ThreadingMixIn
from typing import Any

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

#: Longest wait for the next bytes of a peer, on each stdlib door.
PEER_TIMEOUT_SECS = 30.0
#: Most connections one stdlib door holds at a time; a further one is closed.
MAX_CONNECTIONS = 128
#: Largest request body of an ASGI door: the cap that the stdlib doors apply.
MAX_BODY_BYTES = 1_048_576

_DEFAULT_PORTS = {"http": 80, "https": 443}

Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]


def _own_authorities(port: int | None, scheme: str) -> frozenset[str]:
    """The ``Host`` values of a loopback door on *port*."""
    names = ("127.0.0.1", "localhost", "[::1]")
    own = {f"{name}:{port}" for name in names}
    if port == _DEFAULT_PORTS[scheme]:
        own |= set(names)  # a client leaves the default port out
    return frozenset(own)


def is_own_host(host: str | None, port: int | None) -> bool:
    """True when the ``Host`` header names this loopback door. An absent one does not."""
    return any((host or "").lower() in _own_authorities(port, scheme) for scheme in _DEFAULT_PORTS)


def is_own_origin(origin: str | None, port: int | None) -> bool:
    """True when no ``Origin`` was sent, or it is a page of this loopback door."""
    if origin is None:
        return True
    scheme, _, authority = origin.lower().partition("://")
    return scheme in _DEFAULT_PORTS and authority in _own_authorities(port, scheme)


def is_own_request(headers: Any, port: int | None) -> bool:
    """The whole rule for the headers of a stdlib door: its own ``Host``, and no page but its own."""
    return is_own_host(headers.get("Host"), port) and is_own_origin(headers.get("Origin"), port)


class BoundedThreadingMixIn(ThreadingMixIn):
    """One thread for each connection, and at most :attr:`max_connections` of them."""

    max_connections = MAX_CONNECTIONS

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._places = threading.BoundedSemaphore(self.max_connections)
        super().__init__(*args, **kwargs)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._places.acquire(blocking=False):
            self.shutdown_request(request)  # type: ignore[attr-defined]
            return
        try:
            super().process_request(request, client_address)
        except BaseException:  # no thread took the connection, so no thread gives the place back
            self._places.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._places.release()


def _header(scope: Message, name: bytes) -> str | None:
    """The one value of *name*; repeated values join, so they match no single expected value."""
    values = [value.decode("latin-1") for key, value in scope.get("headers") or () if key.lower() == name]
    return ", ".join(values) if values else None


async def _answer(send: Send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()), (b"connection", b"close")]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class OwnNameOnly:
    """ASGI: the name rule in front of an application that asks for no credential."""

    def __init__(self, app: Any) -> None:
        self._app = app

    async def __call__(self, scope: Message, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            port = (scope.get("server") or (None, None))[1]
            if not (is_own_host(_header(scope, b"host"), port) and is_own_origin(_header(scope, b"origin"), port)):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await _answer(send, 403, "this server answers only to its own loopback address")
                return
        await self._app(scope, receive, send)


class BodyLimit:
    """ASGI: refuse a body above *max_bytes*, by its declared length or else while it arrives."""

    def __init__(self, app: Any, max_bytes: int = MAX_BODY_BYTES) -> None:
        self._app = app
        self._max = max_bytes

    async def __call__(self, scope: Message, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        declared = _header(scope, b"content-length")
        if declared is not None and not (declared.isascii() and declared.isdigit()):
            await _answer(send, 400, "Content-Length is not a length")
        elif declared is not None and (len(declared) > 18 or int(declared) > self._max):
            await _answer(send, 413, "request body too large")
        else:
            await self._counted(scope, receive, send)

    async def _counted(self, scope: Message, receive: Receive, send: Send) -> None:
        taken = 0
        started = refused = False

        async def _receive() -> Message:
            nonlocal taken, refused
            if refused:
                return {"type": "http.disconnect"}
            message = await receive()
            taken += len(message.get("body", b""))
            if taken <= self._max:
                return message
            refused = True
            if not started:
                await _answer(send, 413, "request body too large")
            return {"type": "http.disconnect"}

        async def _send(message: Message) -> None:
            nonlocal started
            if not refused:  # the answer went out already
                started = True
                await send(message)

        try:
            await self._app(scope, _receive, _send)
        except Exception:
            if not refused:  # the application ends on the cut body; that is the refusal, not a fault
                raise


def is_loopback_bind(host: str) -> bool:
    return host in LOOPBACK_HOSTS


__all__ = [
    "BodyLimit",
    "BoundedThreadingMixIn",
    "LOOPBACK_HOSTS",
    "MAX_BODY_BYTES",
    "MAX_CONNECTIONS",
    "OwnNameOnly",
    "PEER_TIMEOUT_SECS",
    "is_loopback_bind",
    "is_own_host",
    "is_own_origin",
    "is_own_request",
]

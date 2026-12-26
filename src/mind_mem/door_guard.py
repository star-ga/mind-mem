# Copyright 2026 STARGA, Inc.
"""Which name an HTTP door answers to.

A loopback door that asks for no credential serves a request only when
``Host`` is its own loopback name and port, and ``Origin``, when a browser
sends one, is that same address. The peer address alone does not show this:
a browser on this machine is a loopback peer for every page it opens.

:class:`OwnNameOnly` carries the rule to the FastAPI and MCP applications. It
imports nothing of either framework, so a door without the extras can use the
plain functions. How much a door gives one peer is in
:mod:`mind_mem.door_limits`. Standard library only.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_DEFAULT_PORTS = {"http": 80, "https": 443}

Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]


def is_loopback_bind(host: str) -> bool:
    return host in LOOPBACK_HOSTS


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


def header_value(scope: Message, name: bytes) -> str | None:
    """The one value of *name*; repeated values join, so they match no single expected value."""
    values = [value.decode("latin-1") for key, value in scope.get("headers") or () if key.lower() == name]
    return ", ".join(values) if values else None


async def answer_json(send: Send, status: int, detail: str) -> None:
    """The whole answer of a refusal, with the connection closed after it."""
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
            if not (is_own_host(header_value(scope, b"host"), port) and is_own_origin(header_value(scope, b"origin"), port)):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await answer_json(send, 403, "this server answers only to its own loopback address")
                return
        await self._app(scope, receive, send)


__all__ = [
    "LOOPBACK_HOSTS",
    "OwnNameOnly",
    "answer_json",
    "header_value",
    "is_loopback_bind",
    "is_own_host",
    "is_own_origin",
    "is_own_request",
]

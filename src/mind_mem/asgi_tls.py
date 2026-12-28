# Copyright 2026 STARGA, Inc.
"""The connection rules of a uvicorn door that serves TLS with its own certificate, from the first byte of a peer.

uvicorn gives its TLS context to the event loop, and the loop tells the HTTP protocol of a connection when the handshake
is done. A peer that opens connections and never sends a handshake took no place and met no limit but the 60 seconds
of the loop. :func:`tls_server` listens on plain TCP and does the handshake itself (``loop.start_tls``): a connection
takes its place first, and one time limit (:data:`~mind_mem.door_limits.PEER_TIMEOUT_SECS`) covers the handshake and the
first request head together. ``mm http-serve`` has the same order (``http_transport._TlsThreadingHTTPServer``).

Needs uvicorn (``[api]``). A server with no certificate does not use this module.
"""

from __future__ import annotations

import asyncio
import ssl
from collections.abc import Callable
from typing import Any

from . import asgi_connections

__all__ = ["tls_server"]


class _Handshake(asyncio.Protocol):
    """One accepted connection until its handshake is done; then the HTTP protocol *app* has it."""

    def __init__(self, app: Any, context: ssl.SSLContext) -> None:
        self._app = app
        self._context = context
        self._early: list[bytes] = []  # what came behind the handshake before the HTTP protocol had the connection
        self._ended = self._lost = self._handed_over = False

    def connection_made(self, transport: Any) -> None:
        self._raw = transport
        if not self._app.places.take(transport):
            transport.abort()
            return
        loop = asyncio.get_running_loop()
        self._timer = loop.call_later(asgi_connections.PEER_TIMEOUT_SECS, transport.abort)
        if transport.is_reading():
            transport.pause_reading()  # the first bytes belong to the handshake
        self._task = loop.create_task(self._secure(loop))

    def data_received(self, data: bytes) -> None:
        self._early.append(data)

    def eof_received(self) -> None:
        self._ended = True

    def connection_lost(self, exc: Exception | None) -> None:
        self._lost = True
        if self._handed_over:  # it was lost before the change of the protocol, and the loop says so after it
            self._app.connection_lost(exc)

    async def _secure(self, loop: asyncio.AbstractEventLoop) -> None:
        secured = None
        try:
            limit = asgi_connections.PEER_TIMEOUT_SECS
            secured = await loop.start_tls(self._raw, self, self._context, server_side=True, ssl_handshake_timeout=limit)
        except Exception:  # nosec B110 -- a refused handshake (no client certificate, TLS 1.2, a port scanner) is an expected outcome
            pass
        finally:
            if secured is None or self._lost:
                self._timer.cancel()
                self._app.places.give_back(self._raw)
                self._raw.abort()
        if secured is not None and not self._lost:
            self._hand_over(secured)

    def _hand_over(self, secured: Any) -> None:
        app = self._app
        app.places.hand_over(self._raw, secured)
        app._head_timer = self._timer  # the limit goes on: it began before the handshake
        self._handed_over = True
        secured.set_protocol(app)
        app.connection_made(secured)
        for data in self._early:
            app.data_received(data)
        if self._ended:
            app.eof_received()


def _after_handshake(protocol: Callable[..., Any], context: ssl.SSLContext) -> Callable[..., _Handshake]:
    return lambda **options: _Handshake(protocol(**options), context)


def tls_server(config: Any) -> Any:
    """A ``uvicorn.Server`` for the loaded TLS *config*, whose HTTP protocol is ``bounded_http_protocol``."""
    import uvicorn

    context = config.ssl

    class TlsServer(uvicorn.Server):  # type: ignore[misc]
        def _log_started_message(self, listeners: Any) -> None:
            config.ssl = context  # uvicorn names the scheme by it
            try:
                super()._log_started_message(listeners)
            finally:
                config.ssl = None

    config.http_protocol_class = _after_handshake(config.http_protocol_class, context)
    config.ssl = None  # the loop gives each connection as it is accepted, with no TLS of its own
    return TlsServer(config)

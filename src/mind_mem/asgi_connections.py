# Copyright 2026 STARGA, Inc.
"""The connection rules of :mod:`mind_mem.door_limits` for a uvicorn door.

uvicorn has no limit on the time or the size of a request head, and none on
the connections of one peer. :func:`bounded_http_protocol` gives its ``http``
option a protocol class that has all three. The body has its limits in
:class:`mind_mem.door_limits.BodyLimit`. Needs uvicorn (``[api]`` or ``[mcp]``).
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from .door_limits import PEER_TIMEOUT_SECS, PeerPlaces

#: Most connections one uvicorn door holds. More than a stdlib door: a connection here costs no thread.
MAX_ASGI_CONNECTIONS = 512
#: Most bytes of a request head that is not complete.
MAX_HEAD_BYTES = 65_536
#: Largest body of the MCP door: its largest tool input (8 MiB) with JSON escapes. It gets the time for it.
MCP_BODY_BYTES = 20 * 1_048_576
MCP_BODY_SECS = 120.0


def _uvicorn_protocol() -> Any:
    """The HTTP/1.1 protocol of uvicorn: the fast parser when it is installed, as uvicorn itself chooses."""
    try:
        from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol
    except ImportError:
        from uvicorn.protocols.http.h11_impl import H11Protocol

        return H11Protocol
    return HttpToolsProtocol


def bounded_http_protocol(host: str) -> Any:
    """The protocol class for one server on *host*; every connection of that server shares its places."""
    places = PeerPlaces(MAX_ASGI_CONNECTIONS, host)
    held: dict[Any, str] = {}  # open transport -> peer address; all on the one event loop

    def _give_back(transport: Any) -> None:
        address = held.pop(transport, None)
        if address is not None:
            places.give_back(address)

    class BoundedProtocol(_uvicorn_protocol()):  # type: ignore[misc]
        _head_timer: asyncio.TimerHandle | None = None
        _head_bytes = 0

        def connection_made(self, transport: Any) -> None:
            super().connection_made(transport)
            for gone in [other for other in held if other.is_closing()]:
                _give_back(gone)  # a WebSocket took this connection over, so connection_lost came to that protocol
            address = str((transport.get_extra_info("peername") or ("",))[0])
            if not places.take(address):
                transport.close()
                return
            held[transport] = address
            self._await_head()

        def connection_lost(self, exc: Exception | None) -> None:
            self._head_arrived()
            _give_back(self.transport)
            super().connection_lost(exc)

        def data_received(self, data: bytes) -> None:
            if self._head_timer is None and not self._serving():
                self._await_head()  # the next request of a kept connection
            self._head_bytes += len(data)
            super().data_received(data)
            if self._serving() or self.transport.get_protocol() is not self:
                self._head_arrived()
            elif self._head_bytes > MAX_HEAD_BYTES and not (self.cycle and self.cycle.more_body):
                self.transport.close()  # not for the rest of a body whose answer went out already: that is dropped

        def _serving(self) -> bool:
            """True from a complete head to the end of its answer."""
            return self.cycle is not None and not self.cycle.response_complete

        def _await_head(self) -> None:
            self._head_bytes = 0
            self._head_timer = self.loop.call_later(PEER_TIMEOUT_SECS, self.transport.close)

        def _head_arrived(self) -> None:
            if self._head_timer is not None:
                self._head_timer.cancel()
                self._head_timer = None

    return BoundedProtocol


def uvicorn_options(host: str) -> dict[str, Any]:
    """The options of every uvicorn door on *host*: the bounded protocol, and the peer address as the socket gives it.

    uvicorn takes the client address out of ``X-Forwarded-For`` when the peer
    is on this machine, so each local caller could name a new address per
    request and pass a limit per address. The header counts only when the
    operator names the proxy in ``FORWARDED_ALLOW_IPS``, uvicorn's own variable.
    """
    return {"http": bounded_http_protocol(host), "proxy_headers": bool(os.environ.get("FORWARDED_ALLOW_IPS", "").strip())}


__all__ = ["MAX_ASGI_CONNECTIONS", "MAX_HEAD_BYTES", "MCP_BODY_BYTES", "MCP_BODY_SECS", "bounded_http_protocol", "uvicorn_options"]

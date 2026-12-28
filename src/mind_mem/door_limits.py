# Copyright 2026 STARGA, Inc.
"""How much of itself an HTTP door gives one peer: time, connections and body bytes.

* **Time.** The whole head of a request has one limit
  (:data:`PEER_TIMEOUT_SECS`), and so has its whole body. The clock does not
  start again when a few more bytes arrive.
* **Connections.** A door has a fixed number of places. On a bind beyond
  loopback one peer address gets at most :data:`PEER_SHARE` of them. On
  loopback every caller has the same address, so there is no share.
* **Bytes.** A body has at most :data:`MAX_BODY_BYTES`.

:class:`TimedRequests` and :class:`BoundedThreadingMixIn` carry the rules to a
stdlib door, :class:`BodyLimit` and :mod:`mind_mem.asgi_connections` to a
uvicorn one. Standard library only.
"""

from __future__ import annotations

import asyncio
import io
import ipaddress
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from typing import Any, ClassVar

from .door_guard import Message, Receive, Send, answer_json, header_value, is_loopback_bind

#: Longest time for one whole request head, and for one whole body.
PEER_TIMEOUT_SECS = 30.0
#: Most connections one stdlib door holds at a time; a further one is closed.
MAX_CONNECTIONS = 128
#: The part of the places that one peer address gets on a bind beyond loopback.
PEER_SHARE = 0.25
#: Largest request body: the cap of every door but MCP HTTP.
MAX_BODY_BYTES = 1_048_576
#: The most bytes, and the most seconds, that a door spends on the body of a request that it refuses.
REFUSED_BODY_BYTES = 65_536
REFUSED_BODY_SECS = 1.0


def peer_key(address: str) -> str:
    """The one peer behind *address*: an IPv4 address, or the /64 network that an IPv6 host picks its addresses from."""
    try:
        ip = ipaddress.ip_address(address.partition("%")[0])
    except ValueError:
        return address  # no IP address (a socket file): the text itself
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is None:
            return str(ipaddress.ip_network((ip, 64), strict=False))
        ip = ip.ipv4_mapped
    return str(ip)


class PeerPlaces:
    """The places of one door that listens on *host*. Safe to use from several threads."""

    def __init__(self, total: int, host: str) -> None:
        self._total = total
        self._each = total if is_loopback_bind(host) else max(1, int(total * PEER_SHARE))
        self._held: Counter[str] = Counter()
        self._lock = threading.Lock()

    def take(self, address: str) -> bool:
        """Take a place for *address*; False when the door, or the share of this peer, is full."""
        peer = peer_key(address)
        with self._lock:
            if self._held.total() >= self._total or self._held[peer] >= self._each:
                return False
            self._held[peer] += 1
            return True

    def give_back(self, address: str) -> None:
        peer = peer_key(address)
        with self._lock:
            self._held[peer] -= 1
            if self._held[peer] <= 0:
                del self._held[peer]


class BoundedThreadingMixIn(ThreadingMixIn):
    """One thread for each connection, and a place in :class:`PeerPlaces` for each thread."""

    max_connections = MAX_CONNECTIONS

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._places = PeerPlaces(self.max_connections, str(self.server_address[0]))  # type: ignore[attr-defined]

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._places.take(str(client_address[0])):
            self.shutdown_request(request)  # type: ignore[attr-defined]
            return
        try:
            super().process_request(request, client_address)
        except BaseException:  # no thread took the connection, so no thread gives the place back
            self._places.give_back(str(client_address[0]))
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._places.give_back(str(client_address[0]))


class _TimedReads(io.RawIOBase):
    """The read side of *connection*, where all reads since :meth:`begin` share one time limit."""

    def __init__(self, connection: Any, seconds: float) -> None:
        super().__init__()
        self._connection = connection
        self._seconds = seconds
        self.begin()

    def begin(self, seconds: float | None = None) -> None:
        self._ends = time.monotonic() + (self._seconds if seconds is None else seconds)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        left = self._ends - time.monotonic()
        if left <= 0:
            raise TimeoutError("the request took too long to arrive")
        self._connection.settimeout(left)
        try:
            return int(self._connection.recv_into(buffer))
        finally:
            self._connection.settimeout(self._seconds)  # a write keeps the full limit


class TimedRequests(BaseHTTPRequestHandler):
    """The standard handler, where ``timeout`` bounds the whole head and the whole body.

    ``handle_one_request`` of the standard library ends the connection on the
    :class:`TimeoutError`.
    """

    timeout: ClassVar[float] = PEER_TIMEOUT_SECS

    def setup(self) -> None:
        super().setup()
        self._reads = _TimedReads(self.connection, self.timeout)
        plain, self.rfile = self.rfile, io.BufferedReader(self._reads)
        plain.close()

    def handle_one_request(self) -> None:
        self._reads.begin()
        super().handle_one_request()

    def begin_body(self) -> None:
        """Start the limit of the body; a handler calls it before it reads one."""
        self._reads.begin()

    def drop_body(self) -> None:
        """Read the body of a request that was refused before its body, so that the answer reaches the sender.

        Some systems reset a connection that is closed with bytes not read, and the sender then gets an error in place
        of the status. A body above :data:`REFUSED_BODY_BYTES`, or one that does not arrive within
        :data:`REFUSED_BODY_SECS`, is not read to its end: the connection ends after the answer, as before.
        """
        try:
            left = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            left = -1
        if left == 0:
            return
        if 0 < left <= REFUSED_BODY_BYTES:
            self._reads.begin(REFUSED_BODY_SECS)
            try:
                while left > 0 and (got := self.rfile.read1(left)):
                    left -= len(got)
            except OSError:  # a slow or broken sender: the rest stays unread
                pass
        if left:
            self.close_connection = True


class BodyLimit:
    """ASGI: refuse a body above *max_bytes*, by its declared length or else while it arrives, or one slower than *seconds*."""

    def __init__(self, app: Any, max_bytes: int = MAX_BODY_BYTES, seconds: float | None = None) -> None:
        self._app = app
        self._max = max_bytes
        self._seconds = PEER_TIMEOUT_SECS if seconds is None else seconds

    async def __call__(self, scope: Message, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        declared = header_value(scope, b"content-length")
        if declared is not None and not (declared.isascii() and declared.isdigit()):
            await answer_json(send, 400, "Content-Length is not a length")
        elif declared is not None and (len(declared) > 18 or int(declared) > self._max):
            await answer_json(send, 413, "request body too large")
        else:
            await self._counted(scope, receive, send)

    async def _counted(self, scope: Message, receive: Receive, send: Send) -> None:
        taken = 0
        ends: float | None = None  # the clock starts at the first read
        started = refused = complete = False

        async def _refuse(status: int, detail: str) -> Message:
            nonlocal refused
            refused = True
            if not started:
                await answer_json(send, status, detail)
            return {"type": "http.disconnect"}

        async def _receive() -> Message:
            nonlocal taken, ends, complete
            if refused:
                return {"type": "http.disconnect"}
            if complete:
                return await receive()  # the wait for the end of the connection: no limit
            ends = ends if ends is not None else time.monotonic() + self._seconds
            try:
                async with asyncio.timeout(ends - time.monotonic()):
                    message = await receive()
            except TimeoutError:
                return await _refuse(408, "request body took too long")
            taken += len(message.get("body", b""))
            complete = not message.get("more_body", False)
            return message if taken <= self._max else await _refuse(413, "request body too large")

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


__all__ = [
    "BodyLimit",
    "BoundedThreadingMixIn",
    "MAX_BODY_BYTES",
    "MAX_CONNECTIONS",
    "PEER_SHARE",
    "PEER_TIMEOUT_SECS",
    "PeerPlaces",
    "TimedRequests",
    "peer_key",
]

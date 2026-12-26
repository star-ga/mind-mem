# Copyright 2026 STARGA, Inc.
"""A client that sends its request in small pieces, for the time limits of the HTTP doors."""

from __future__ import annotations

import select
import socket

#: The limit that a test sets on the door, and how long the slow client takes: no single wait is over the limit.
LIMIT_SECS = 1.0
PIECES = 10
PAUSE_SECS = 0.4


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def request_bytes(line: str, port: int, headers: dict[str, str] | None = None) -> bytes:
    fields = {"Host": f"127.0.0.1:{port}", "Connection": "close", **(headers or {})}
    return "\r\n".join([f"{line} HTTP/1.1", *(f"{name}: {value}" for name, value in fields.items()), "", ""]).encode()


def answer_to(port: int, at_once: bytes, in_pieces: bytes = b"") -> bytes:
    """The first bytes of the answer, or ``b""`` when the door closed the connection without one."""
    with socket.create_connection(("127.0.0.1", port), timeout=20) as sock:
        try:
            sock.sendall(at_once)
            step = max(1, len(in_pieces) // PIECES)
            for start in range(0, len(in_pieces), step):
                if select.select([sock], [], [], PAUSE_SECS)[0]:
                    break  # an answer, or the end of the connection
                sock.sendall(in_pieces[start : start + step])
        except OSError:
            pass  # closed while the client still sends
        try:
            return sock.recv(64)
        except ConnectionError:
            return b""


def is_closed(sock: socket.socket, wait: float = 2.0) -> bool:
    """True when the door ended this silent connection within *wait*."""
    sock.settimeout(wait)
    try:
        return sock.recv(1) == b""
    except TimeoutError:
        return False
    except ConnectionError:
        return True

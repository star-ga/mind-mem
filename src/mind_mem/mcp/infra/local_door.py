# Copyright 2026 STARGA, Inc.
"""Whether this server speaks with the one local client that started it (stdio), or with callers over a network.

Closed until the server opens it: a new way to serve the tools counts its callers as network callers by default.
"""

from __future__ import annotations

__all__ = ["is_local", "serve_local"]

_local = False


def serve_local(local: bool) -> None:
    """The server says at its start whether its transport is stdio."""
    global _local
    _local = local


def is_local() -> bool:
    return _local

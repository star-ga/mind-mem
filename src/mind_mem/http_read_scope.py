# Copyright 2026 STARGA, Inc.
"""What a token reads on ``mm http-serve``: the namespaces that the same token reads on REST and MCP HTTP.

A static token is one principal on every door (``mind-mem-user``,
``mind-mem-admin``). With no ACL file REST and MCP HTTP give it ``shared``,
not the corpus at the root of the workspace; with one, this door serves no
content. It gave every token the whole workspace. It does so now only when the
operator says it: ``MIND_MEM_HTTP_WHOLE_CORPUS=1``. A request that needs no
token (the loopback opt-in) names nobody and reads as a local operator does.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

#: The operator's written choice: each token of ``mm http-serve`` reads the whole workspace.
WHOLE_CORPUS_ENV = "MIND_MEM_HTTP_WHOLE_CORPUS"

_READER: ContextVar[str | None] = ContextVar("mind_mem_http_reader", default=None)


def whole_corpus_chosen() -> bool:
    return os.environ.get(WHOLE_CORPUS_ENV, "").strip().lower() in ("1", "true", "yes", "on")


@contextmanager
def reading_as(principal: str) -> Iterator[None]:
    """Run a route for *principal*; the empty name reads the whole workspace, and so does the operator's choice."""
    token = _READER.set(None if not principal or whole_corpus_chosen() else principal)
    try:
        yield
    finally:
        _READER.reset(token)


def reader() -> str | None:
    """The principal whose namespaces bound the present read, else ``None``."""
    return _READER.get()


def reader_for(claimed: str | None) -> str | None:
    """The agent id a search runs under. :class:`PermissionError` when a bounded caller names another one."""
    bound = reader()
    if bound is None:
        return claimed
    if claimed not in (None, "", bound):
        raise PermissionError(f"this token reads as {bound!r}, not as another agent_id; {_way_out()}")
    return bound


def bounded_listing(workspace: str, *, active_only: bool) -> list[dict[str, Any]] | None:
    """The admitted blocks that the present reader may list, ``None`` for the whole workspace."""
    bound = reader()
    if bound is None:
        return None
    from .block_parser import get_active
    from .namespace_retrieval import admitted_namespace_blocks

    blocks = list((admitted_namespace_blocks(workspace, bound) or {}).values())
    return get_active(blocks) if active_only else blocks


def described(payload: dict[str, Any]) -> dict[str, Any]:
    """*payload* with the bound of the read in it, so that a short answer does not look like an empty workspace."""
    bound = reader()
    if bound is None:
        return payload
    return {**payload, "read_scope": {"principal": bound, "namespaces": ["shared"], "note": _way_out()}}


def _way_out() -> str:
    return f"to serve the whole workspace to each token, start the server with {WHOLE_CORPUS_ENV}=1"


__all__ = ["WHOLE_CORPUS_ENV", "bounded_listing", "described", "reader", "reader_for", "reading_as", "whole_corpus_chosen"]

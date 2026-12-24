# Copyright 2026 STARGA, Inc.
"""One read of ``mind-mem.json`` for each query.

A query passes several modules that each read the workspace configuration
(the store backend, the revocation policy, the extraction settings, the MCP
config, the served ledger switch). Inside :func:`config_scope` the first read
of a workspace's file is kept, as what the read gave (the parsed value, or the
error it raised), and every later reader of the same workspace in that query
gets a copy of that outcome and applies its own rule for a missing or bad
file. So one query reads the file once and every module sees the same bytes.
A scope that opens inside another one shares it. Outside a scope nothing is
kept and each call reads the file.
"""

from __future__ import annotations

import copy
import functools
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar, cast

from . import search_key

_F = TypeVar("_F", bound=Callable[..., Any])

_scope: ContextVar[dict[str, tuple[bool, Any, BaseException | None]] | None] = ContextVar("mind_mem_query_config_scope", default=None)


@contextmanager
def config_scope() -> Iterator[None]:
    """Keep the first read of each workspace's configuration for the rest of this query."""
    if _scope.get() is not None:
        yield
        return
    token = _scope.set({})
    try:
        with search_key.key_scope():  # and one key derivation per workspace for the search
            yield
    finally:
        _scope.reset(token)


def in_scope() -> bool:
    """True inside a :func:`config_scope`: a read then gives the query's kept outcome."""
    return _scope.get() is not None


def _read(path: str) -> tuple[bool, Any, BaseException | None]:
    if not os.path.isfile(path):
        return False, None, None
    try:
        from .file_share import read_watched  # a refusal that stays is one log line, not one per query

        return True, json.loads(read_watched(path)), None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return True, None, exc


def read_config(workspace: str) -> tuple[bool, Any, BaseException | None]:
    """``(exists, parsed value, error)`` of *workspace*'s ``mind-mem.json``: read once in a scope, a copy after."""
    path = os.path.join(os.path.abspath(workspace), "mind-mem.json")
    kept = _scope.get()
    if kept is None:
        return _read(path)
    key = os.path.realpath(path)
    if key not in kept:
        kept[key] = _read(path)
    exists, value, error = kept[key]
    return exists, copy.deepcopy(value), error


def per_query(fn: _F) -> _F:
    """Run each call of *fn* in one :func:`config_scope`."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with config_scope():
            return fn(*args, **kwargs)

    return cast(_F, wrapper)


def query_traced(span_name: str) -> Callable[[_F], _F]:
    """:func:`mind_mem.telemetry.traced` around a call that runs in one :func:`config_scope`."""
    from .telemetry import traced

    def decorate(fn: _F) -> _F:
        return cast(_F, traced(span_name)(per_query(fn)))

    return decorate


__all__ = ["config_scope", "in_scope", "per_query", "query_traced", "read_config"]

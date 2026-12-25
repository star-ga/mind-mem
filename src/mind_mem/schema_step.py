# Copyright 2026 STARGA, Inc.
"""The switch that keeps a PostgreSQL store from running its schema step.

A PostgreSQL store looks at its schema before its first statement, and runs its
schema step (``CREATE``, ``ALTER``, the one-time migrations) when something is
missing: before a write always, before a read only when the read needs it. That
is right for a workspace in use, and wrong for a command that promises to read only: inside
:func:`without_schema_step` a store sends the statement it was asked for, with
no DDL and no write of its own. The caller must know that the tables exist (``mm doctor`` asks the
store with ``ping`` first). A store with an older schema then fails its read,
and the caller reports it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_OFF: ContextVar[bool] = ContextVar("mind_mem_schema_step_off", default=False)


def schema_step_is_off() -> bool:
    """True inside :func:`without_schema_step`."""
    return _OFF.get()


@contextmanager
def without_schema_step() -> Iterator[None]:
    """No PostgreSQL store runs its schema step in this block (this thread or task only)."""
    token = _OFF.set(True)
    try:
        yield
    finally:
        _OFF.reset(token)

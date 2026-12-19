# Copyright 2026 STARGA, Inc.
"""Stores that one recall opens, closed before that recall returns.

A recall opens a block-metadata store for its own use. Nothing closed it, so
each call left the store's SQLite descriptors open until the cyclic garbage
collector ran, and a process that runs the collector rarely went past its
open-file limit. :func:`closes_call_stores` wraps a call in an
:class:`contextlib.ExitStack`; :func:`close_with_call` puts a store on the
stack of the call that is running, so the store closes on the result path and
on every error path.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import os
from typing import Any, Callable, TypeVar

_F = TypeVar("_F", bound=Callable[..., Any])
_S = TypeVar("_S")

_CALL: contextvars.ContextVar[contextlib.ExitStack | None] = contextvars.ContextVar("recall_call_stores", default=None)


def closes_call_stores(fn: _F) -> _F:
    """Close each store that *fn* hands to :func:`close_with_call`, when *fn* returns or raises."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with contextlib.ExitStack() as stack:
            token = _CALL.set(stack)
            try:
                return fn(*args, **kwargs)
            finally:
                _CALL.reset(token)

    return wrapper  # type: ignore[return-value]


def _running_call() -> contextlib.ExitStack:
    stack = _CALL.get()
    if stack is None:
        raise RuntimeError("a call store was opened outside a call that closes it")
    return stack


def close_with_call(store: _S) -> _S:
    """Close *store* when the call that is running returns; outside such a call, close it now and refuse."""
    try:
        stack = _running_call()
    except RuntimeError:
        store.close()  # type: ignore[attr-defined]
        raise
    stack.callback(store.close)  # type: ignore[attr-defined]
    return store


def open_block_meta(workspace: str, manager: Callable[[str], Any], log: Any) -> Any:
    """The block-metadata store of this recall, or None when it cannot be opened.

    The reader-side ``if os.path.isdir(meta_dir)`` that used to guard this
    is gone. ``.mind-mem/`` was in no DIRS list until 5.0.2, so on EVERY
    workspace ``mind-mem-init`` has ever produced the directory was absent,
    the guard pre-empted BlockMetadataManager's own create-on-first-use, and
    ``meta_mgr`` was permanently None: the importance boost was a constant
    1.0 and ``record_access`` / ``evolve_keywords`` never fired. Adding the
    directory to DIRS fixes NEW workspaces only; creating it here is what
    reaches the existing ones.
    """
    _running_call()  # a wiring error raises here, before any store is built, and is not logged as an init failure
    try:
        meta_db = os.path.join(workspace, ".mind-mem", "block_meta.db")
        os.makedirs(os.path.dirname(meta_db), mode=0o700, exist_ok=True)
        return close_with_call(manager(meta_db))
    except Exception as e:
        log.warning("block_metadata_init_failed", error=str(e))
        return None

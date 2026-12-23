# Copyright 2026 STARGA, Inc.
"""One key derivation per search: the key of a workspace, kept for the rest of one search.

A search reads its workspace's sealed files more than once (the door start, the
legs, the exit). Each read used to start a key manager, and each start derived
the key again (600,000 rounds of PBKDF2). In a search scope the key is derived
once and kept, bound to the bytes of ``salt`` and ``salt.check`` that it was
derived from. When those bytes change during the search (a rotation), the key
is derived once more; when they change again, the search refuses. Nothing is
kept across searches, and a key is kept per passphrase, so two searches with
two passphrases never share one.
"""

from __future__ import annotations

import hashlib
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

#: The refusal of a search whose key folder changed twice while it ran.
CHANGED_TWICE = "the key of this workspace changed twice during one search: nothing was served; try again"


class _Bound(NamedTuple):
    salt: bytes
    check: bytes | None
    key: bytes
    again: bool  #: this key was derived again after a change


class _Scope:
    """The keys of one search, shared with the worker threads it starts; one derivation at a time."""

    def __init__(self) -> None:
        self.keys: dict[tuple[str, bytes], _Bound] = {}
        self.lock = threading.Lock()


_keys: ContextVar[_Scope | None] = ContextVar("mind_mem_search_keys", default=None)


@contextmanager
def key_scope() -> Iterator[None]:
    """Keep each derived key for the rest of this search; an inner scope uses the outer one."""
    if _keys.get() is not None:
        yield
        return
    token = _keys.set(_Scope())
    try:
        yield
    finally:
        _keys.reset(token)


def current() -> _Scope | None:
    """The key scope of this search, for a worker thread that the search starts (see :func:`carried`)."""
    return _keys.get()


@contextmanager
def carried(scope: _Scope | None) -> Iterator[None]:
    """Run a worker thread of a search in that search's key scope, so the worker derives no key of its own."""
    if scope is None or _keys.get() is scope:
        yield
        return
    token = _keys.set(scope)
    try:
        yield
    finally:
        _keys.reset(token)


def _check(keys_dir: str) -> bytes | None:
    try:
        with open(os.path.join(keys_dir, "salt.check"), "rb") as handle:
            return handle.read()
    except FileNotFoundError:
        return None


def derive(keys_dir: str, passphrase: str, salt: bytes, make: Callable[[], bytes]) -> bytes:
    """The key of *keys_dir* for *passphrase*: kept in a search, derived by *make* outside one or when its files changed.

    Raises:
        StoreRefused: cause ``start_failed``, when ``salt`` or ``salt.check`` changed a second time in this search.
    """
    scope = _keys.get()
    if scope is None:
        return make()
    name = (os.path.realpath(keys_dir), hashlib.sha256(passphrase.encode("utf-8")).digest())
    check = _check(keys_dir)
    with scope.lock:
        bound = scope.keys.get(name)
        if bound is not None and (bound.salt, bound.check) == (salt, check):
            return bound.key
        if bound is not None and bound.again:
            from .storage.refusal import StoreRefused

            raise StoreRefused(CHANGED_TWICE, cause="start_failed", workspace=os.path.dirname(keys_dir))
        key = make()
        scope.keys[name] = _Bound(salt, check, key, again=bound is not None)
        return key


__all__ = ["CHANGED_TWICE", "carried", "current", "derive", "key_scope"]

# Copyright 2026 STARGA, Inc.
"""One key derivation per search: the key of a workspace, kept for the rest of one search.

A search reads its workspace's sealed files more than once (the door start, the
legs, the exit). Each read used to start a key manager, and each start derived
the key again (600,000 rounds of PBKDF2). In a search scope the key is derived
once and kept, bound to the bytes of ``salt`` that it was derived from (the key
is a function of the passphrase and the salt; ``salt.check`` is made from the
key). When the salt changes during the search (a rotation), the key is derived
once more; when it changes again, the search refuses. A rotation that writes
the salt and then the check value is one change. No seal takes its answer from
the scope. Nothing is kept across searches (a command that stays up runs
outside any scope, so each search it serves opens its own), and a key is kept
per passphrase, so two searches with two passphrases never share one.
"""

from __future__ import annotations

import hashlib
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, NamedTuple, TypeVar

_T = TypeVar("_T")

#: The refusal of a search whose key folder changed twice while it ran.
CHANGED_TWICE = "the key of this workspace changed twice during one search: nothing was served; try again"


class _Bound(NamedTuple):
    salt: bytes
    key: Any  #: what *make* gave: the key pair of the manager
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


@contextmanager
def outside() -> Iterator[None]:
    """Run a body that stays up (a server, a daemon) in no key scope: each search it serves opens its own.

    A scope kept for the life of a process would keep a key across searches, and a second rotation of
    the salt would refuse every later search until the process ends.
    """
    token = _keys.set(None)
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


def derive(keys_dir: str, passphrase: str, salt: bytes, make: Callable[[], _T]) -> _T:
    """The key of *keys_dir* for *passphrase*: kept in a search, derived by *make* outside one or when its files changed.

    Raises:
        StoreRefused: cause ``start_failed``, when ``salt`` changed a second time in this search.
    """
    scope = _keys.get()
    if scope is None:
        return make()
    name = (os.path.realpath(keys_dir), hashlib.sha256(passphrase.encode("utf-8")).digest())
    with scope.lock:
        bound = scope.keys.get(name)
        if bound is not None and bound.salt == salt:
            return bound.key  # type: ignore[no-any-return]
        if bound is not None and bound.again:
            from .storage.refusal import StoreRefused

            raise StoreRefused(CHANGED_TWICE, cause="start_failed", workspace=os.path.dirname(keys_dir))
        key = make()
        scope.keys[name] = _Bound(salt, key, again=bound is not None)
        return key


__all__ = ["CHANGED_TWICE", "carried", "current", "derive", "key_scope", "outside"]

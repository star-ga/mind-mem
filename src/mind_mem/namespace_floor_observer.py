# Copyright 2026 STARGA, Inc.
"""Read-only view of the namespace floor stage, for floor calibration (M3).

Recall calls :func:`observe_floor_stage` with the scored candidates just before
any namespace floor or cut is applied. Nothing is observed unless a caller has
bound an observer with :func:`observing_floor_stage`; unbound, the call reads
one context variable and returns. An observer sees the candidates and must not
change them: it receives a shallow copy of each hit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

FloorObserver = Callable[[list[dict[str, Any]]], None]
_OBSERVER: ContextVar[FloorObserver | None] = ContextVar("mind_mem_floor_observer", default=None)

__all__ = ["FloorObserver", "observe_floor_stage", "observing_floor_stage"]


def observe_floor_stage(hits: list[dict[str, Any]]) -> None:
    """Hand copies of *hits* to the bound observer, if any. Never changes *hits*."""
    observer = _OBSERVER.get()
    if observer is not None:
        observer([dict(hit) for hit in hits])


@contextmanager
def observing_floor_stage(observer: FloorObserver) -> Iterator[None]:
    """Bind *observer* to the floor stage for the duration of the block."""
    token = _OBSERVER.set(observer)
    try:
        yield
    finally:
        _OBSERVER.reset(token)

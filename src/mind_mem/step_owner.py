# Copyright 2026 STARGA, Inc.
"""Whether a step of several writes is still running, or ended before its last write.

A step that writes more than once leaves the first write with a mark of the process that made it (:func:`mark`). A later
reader that finds the first write and not the last asks :func:`has_ended`. "No" means that the step is at work now, in
this process or in another one of this machine: its last write is on the way and is not to be written twice.

The mark names the machine by a digest, never by its name, then the process by its number and start time
(:mod:`mind_mem.lock_owner`). A step of another machine, one with no mark (written by 5.0.7 or older) and one of a
process that lives on count as ended after :data:`LONGEST_STEP`.
"""

from __future__ import annotations

import functools
import hashlib
import os
import platform
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Final

from . import lock_owner

__all__ = ["LONGEST_STEP", "has_ended", "mark", "running"]

#: No step takes longer than this. Only a step whose process can not be asked, or still lives, waits for it.
LONGEST_STEP: Final = timedelta(hours=1)

_RUNNING: set[str] = set()  # the steps of this process, by a key of their own


@functools.lru_cache(maxsize=1)
def _machine() -> str:
    return hashlib.sha256(platform.node().encode("utf-8", "replace")).hexdigest()[:12]


def mark() -> str:
    """The mark of this process for the first write of a step."""
    return f"{_machine()} {lock_owner.claim().decode().strip()}"


@contextmanager
def running(key: str) -> Iterator[None]:
    """The step *key* of this process runs inside of this block."""
    _RUNNING.add(key)
    try:
        yield
    finally:
        _RUNNING.discard(key)


def _lives(pid: int, started: str) -> bool:
    """Whether the process that made the mark can still be alive. What is not known counts as alive."""
    if sys.platform == "win32":
        from .mind_filelock import FileLock

        return FileLock._pid_exists_win(pid) is not False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # it is there, and belongs to another account
        pass
    return not lock_owner.is_another(pid, started)


def has_ended(owner: object, key: str, since: datetime) -> bool:
    """Whether the step *key*, whose first write carries the mark *owner* and the time *since*, runs no more."""
    if key in _RUNNING:
        return False
    if datetime.now(timezone.utc) - since > LONGEST_STEP:
        return True
    machine, _, claim = str(owner or "").partition(" ")
    if machine != _machine():
        return False
    try:
        pid, started = lock_owner.read_claim(claim)
    except ValueError:
        return False
    return pid == os.getpid() or not _lives(pid, started)

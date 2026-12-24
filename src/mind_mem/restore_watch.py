# Copyright 2026 STARGA, Inc.
"""A read beside a restore gives every block or a refusal, never a part of the blocks as if it were all.

A restore of an archive with other keys moves the present files aside and then writes those of the archive. In between
a file is in neither place. Its first step makes a mark and a new folder below ``.mind-mem-aside/``, and its last step
takes the mark away. So a reader needs one look at the names in that folder:

* :func:`settled`, before it lists the files, waits for a restore that runs, as a writer does;
* :func:`refuse_if_restored`, after it read, refuses when a restore began in the meantime.

A workspace where no restore moved a file has no such folder, and each look costs one refused ``listdir``. A rotation
moves no file, so nobody waits for one here.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager, suppress

from . import key_check
from .aside import ASIDE_DIR
from .sealed_set import KEYS_DIR
from .storage.refusal import StoreRefused

__all__ = ["RUNNING", "clear", "refuse_if_restored", "running", "settled"]

#: The mark of a restore that moves files. One that was killed leaves it, and nobody waits for a restore whose lock is gone.
RUNNING = "running"


def _names(root: str) -> frozenset[str]:
    try:
        return frozenset(os.listdir(os.path.join(root, ASIDE_DIR)))
    except OSError:
        return frozenset()


def running(root: str) -> None:
    """Mark the workspace *root* before its first file moves. The restore holds the lock of the keys."""
    os.makedirs(os.path.join(root, ASIDE_DIR), mode=0o700, exist_ok=True)
    with open(os.path.join(root, ASIDE_DIR, RUNNING), "wb"):
        pass


@contextmanager
def clear(root: str) -> Iterator[None]:
    """Take the mark away when the body ends, also when it fails."""
    try:
        yield
    finally:
        with suppress(OSError):
            os.unlink(os.path.join(root, ASIDE_DIR, RUNNING))


def settled(root: str) -> frozenset[str]:
    """What stands for the state of the workspace *root* while no restore moves its files, for :func:`refuse_if_restored`.

    Raises:
        StoreRefused: a restore runs and did not end in time.
    """
    from .key_guard import wait_for_the_keys

    keys_dir = os.path.join(root, KEYS_DIR)
    while RUNNING in (names := _names(root)):
        lock = os.path.join(os.path.realpath(keys_dir), key_check.ROTATION_LOCK)
        if key_check.is_held(keys_dir) or not os.path.lexists(lock + ".lock"):
            break  # this is the restore itself, or it died
        wait_for_the_keys(keys_dir)
    return names


def refuse_if_restored(root: str, before: frozenset[str]) -> None:
    """Refuse when a restore began to move files of the workspace *root* after *before* was taken.

    Raises:
        StoreRefused: with the cause ``keys_changed``.
    """
    if _names(root) != before:
        message = "a restore changed the files of this workspace after it was opened: open it again"
        raise StoreRefused(message, cause="keys_changed", workspace=root)

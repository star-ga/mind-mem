# Copyright 2026 STARGA, Inc.
"""Nothing is sealed under a key that is not the workspace's key any more, while a restore changes the keys.

A forced restore changes the salt of a workspace, and with it the key of every sealed file. A writer that read the old
salt before and writes after it leaves a file that nothing opens, and was told "ok".

There is one lock for it, the rotation lock of :mod:`mind_mem.key_check`. Each writer that seals holds it from its check
of the key to its replace, and so does a passphrase rotation. A restore holds it from its check to its last write
(:func:`exclusive`), and with it the lock of each file of sealed lines, whose writers take that one alone.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager

from . import key_check
from .apply_restore_record import file_lock
from .lock_owner import named
from .mind_filelock import LockTimeout

__all__ = ["FILE_WAIT", "KeysBusy", "exclusive", "wait_for_the_keys"]

#: How long a restore waits for the writers, before it wrote anything.
CHANGE_WAIT = 30.0
#: How long a restore that began to write waits for the lock of one file: stopping there would leave it half done.
FILE_WAIT = 60.0
#: How long a backup waits for a restore or a rotation.
READER_WAIT = 10.0


class KeysBusy(RuntimeError):
    """A writer, a rotation or an apply did not end in time: the keys were not changed, and nothing was written."""


def wait_for_the_keys(keys_dir: str) -> None:
    """Return when no restore, no rotation and no seal runs. A lock that a dead process left is taken away by the attempt."""
    if os.path.lexists(os.path.join(os.path.realpath(keys_dir), key_check.ROTATION_LOCK + ".lock")):
        why = "a restore or a passphrase rotation of this workspace is running: try again when it is done; nothing was written"
        with key_check.rotation_lock(keys_dir, why, wait=READER_WAIT):
            pass


@contextmanager
def exclusive(workspace: str, keys_dirs: Iterable[str]) -> Iterator[None]:
    """Hold the keys in *keys_dirs* of *workspace*: no rotation, no restore and no seal runs beside the body.

    Raises:
        KeysBusy: one of them did not end in :data:`CHANGE_WAIT` seconds.
    """
    from .sealed_graph_rows import SEALED_LINE_FILES

    folders = sorted({os.path.realpath(folder) for folder in keys_dirs})
    with ExitStack() as held:
        try:
            for folder in folders:
                path = os.path.join(folder, key_check.ROTATION_LOCK)
                held.enter_context(key_check.change_lock(folder, wait=CHANGE_WAIT))
            for rel in SEALED_LINE_FILES if folders else ():
                path = os.path.realpath(os.path.join(workspace, rel))
                if os.path.isdir(os.path.dirname(path)):
                    held.enter_context(file_lock(path, timeout=CHANGE_WAIT))
        except LockTimeout:
            raise KeysBusy(
                "another process writes to a sealed file, restores or rotates the passphrase of this workspace, and did not end "
                f"({named(path + '.lock')}): stop it and try again; nothing was written"
            ) from None
        yield

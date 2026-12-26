# Copyright 2026 STARGA, Inc.
"""Nothing is sealed under a key that is not the workspace's key any more, while a restore or a rotation changes the keys.

A forced restore and a passphrase rotation change the salt of a workspace, and with it the key of every sealed file. A
writer that read the old salt before and writes after it leaves a file that nothing opens, and was told "ok".

One lock in the key folder (``rotation``) says that the keys are being changed. :func:`exclusive` takes it and then waits
for each file lock that is held in the corpus. A writer that seals takes the lock of its file first and then looks for
the ``rotation`` lock (:func:`check`). So one of the two always sees the other: the change waits for a writer that has its
file, and a writer that comes later is told to try again. A writer that was made before the change has a salt that is not
the one on disk, and is told to open the workspace again. In both cases nothing is written.

A writer that waits holds nothing (:func:`sealing`, :func:`window`). One that holds the lock of a file asks only for a
moment, and the change gives its own lock back while it waits for a file, so the two never wait for each other.
"""

from __future__ import annotations

import itertools
import os
import time
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from typing import Any

from .apply_restore_record import file_lock
from .corpus_registry import BACKUP_DIRS, is_ledger_target
from .file_share import open_bytes
from .key_service import is_lost
from .lock_owner import named
from .mind_filelock import FileLock, LockTimeout
from .private_files import make_dirs

__all__ = ["FILE_WAIT", "ROTATION_LOCK", "KeysBusy", "check", "exclusive", "is_mine", "sealing", "wait_for_the_keys", "window"]

ROTATION_LOCK = "rotation"
#: How long a writer waits for a restore or a rotation: with no lock in its hand, and with the lock of its file.
WRITER_WAIT, WRITER_WAIT_WITH_A_FILE = 10.0, 0.5
#: How long a restore or a rotation waits for the writers in all, and how long it lets them go on between two tries.
CHANGE_WAIT, LET_THEM_GO_ON = 30.0, 0.15
#: How long it waits for one file in a try. The first tries are shorter than the wait of a writer that has its file, so that
#: writer ends its write. The later ones are longer: where writers follow each other without a pause, they are told to wait.
ONE_FILE_WAIT, ONE_FILE_WAIT_LATER, FIRST_TRIES = 0.2, 2.0, 3
#: How long a restore that began to write waits for the lock of one file: stopping there would leave it half done.
FILE_WAIT = 60.0

#: The key folders that this context changes, or has a write window under.
_MINE: ContextVar[frozenset[str]] = ContextVar("mind_mem_key_guard_mine", default=frozenset())


class KeysBusy(RuntimeError):
    """A writer or an apply did not end in time: the keys were not changed, and nothing was written."""


def is_mine(keys_dir: str) -> bool:
    """True when this context holds the keys in *keys_dir* itself: a restore, a rotation or a write window runs in it."""
    return os.path.realpath(keys_dir) in _MINE.get()


def _lock_of(keys_dir: str) -> str:
    return os.path.join(os.path.realpath(keys_dir), ROTATION_LOCK)


@contextmanager
def _as_mine(keys_dirs: Iterable[str]) -> Iterator[None]:
    token = _MINE.set(_MINE.get() | {os.path.realpath(folder) for folder in keys_dirs})
    try:
        yield
    finally:
        _MINE.reset(token)


def _refused(keys_dir: str, why: str, *, cause: str = "keys_changed") -> Exception:
    from .storage.refusal import StoreRefused

    return StoreRefused(f"{why}; nothing was written", cause=cause, workspace=os.path.dirname(os.path.realpath(keys_dir)))


def wait_for_the_keys(keys_dir: str, seconds: float = WRITER_WAIT) -> None:
    """Return when no restore and no rotation runs. A lock that a dead process left is taken away by the attempt."""
    path = _lock_of(keys_dir)
    if os.path.realpath(keys_dir) in _MINE.get() or not os.path.lexists(path + ".lock"):
        return
    try:
        with FileLock(path, timeout=seconds):
            pass
    except LockTimeout:
        why = f"a restore or a passphrase rotation of this workspace is running ({named(path + '.lock')}): try again when it is done"
        raise _refused(keys_dir, why) from None


def check(manager: Any) -> None:
    """Refuse when *manager* may not seal now. The caller holds the lock of the file that it writes next.

    Raises:
        StoreRefused: the keys are being changed, or they were changed after *manager* was made (cause ``keys_changed``), or the
            workspace seals with a data key that *manager* does not have (``data_key_unusable``).
    """
    keys_dir = manager._keys_dir
    if os.path.realpath(keys_dir) in _MINE.get():
        return
    wait_for_the_keys(keys_dir, WRITER_WAIT_WITH_A_FILE)
    try:
        with open_bytes(os.path.join(keys_dir, "salt")) as handle:
            now = handle.read()
    except OSError as exc:
        raise _refused(keys_dir, f"the salt of the workspace cannot be read ({type(exc).__name__})") from exc
    if now != manager._salt:
        raise _refused(keys_dir, "a restore or a passphrase rotation changed the keys of the workspace after it was opened: open it again")
    if manager._kms is None and is_lost(keys_dir):
        why = "this workspace seals with the data key of the key service, and the master key or the package 'cryptography' is not there"
        raise _refused(keys_dir, why, cause="data_key_unusable")


@contextmanager
def sealing(manager: Any, path: str) -> Iterator[None]:
    """Hold the lock of the file *path* for one write by *manager*, and refuse when its key is not the workspace's key."""
    wait_for_the_keys(manager._keys_dir)
    with file_lock(path):
        check(manager)
        yield


@contextmanager
def window(manager: Any, path: str) -> Iterator[None]:
    """Keep a restore and a rotation out while the file *path* is opened, written and sealed again by *manager*."""
    wait_for_the_keys(manager._keys_dir)
    make_dirs(os.path.dirname(path))
    with FileLock(path + ".window"):
        check(manager)
        with _as_mine([manager._keys_dir]):
            yield


def _held_files(workspace: str) -> Iterator[str]:
    """Each file of the corpus that has a lock beside it, but no ledger: the record of a restore writes those itself."""
    for top in BACKUP_DIRS:
        for root, _dirs, names in os.walk(os.path.join(workspace, top)):
            for name in names:
                path = os.path.join(root, name[: -len(".lock")])
                if name.endswith(".lock") and not is_ledger_target(workspace, os.path.relpath(path, workspace)):
                    yield path


def _writers_done(workspace: str, wait: float) -> str | None:
    """Wait a moment for each writer that has a file of the corpus; the name of a file that stayed held, or ``None``."""
    for path in _held_files(workspace):
        try:
            with file_lock(path, timeout=wait):
                pass
        except LockTimeout:
            return os.path.relpath(path, workspace)
        except OSError:
            continue  # its folder went away with the writer
    return None


@contextmanager
def exclusive(workspace: str, keys_dirs: Iterable[str], *, wait: float | None = None) -> Iterator[None]:
    """Hold the keys in *keys_dirs* of *workspace*: no rotation, no restore and no seal runs beside the body.

    Raises:
        KeysBusy: another change runs, or a writer did not end in *wait* seconds (:data:`CHANGE_WAIT`).
    """
    folders = sorted({os.path.realpath(folder) for folder in keys_dirs} - _MINE.get())
    end = time.monotonic() + (CHANGE_WAIT if wait is None else wait)
    for number in itertools.count():
        with ExitStack() as held:
            try:
                for folder in folders:
                    path = _lock_of(folder)
                    held.enter_context(FileLock(path, timeout=max(end - time.monotonic(), 0.1)))
            except LockTimeout:
                running = f"another restore or passphrase rotation of this workspace is running ({named(path + '.lock')})"
                raise KeysBusy(f"{running}; nothing was written") from None
            busy = _writers_done(workspace, ONE_FILE_WAIT if number < FIRST_TRIES else ONE_FILE_WAIT_LATER) if folders else None
            if busy is None:
                with _as_mine(folders):
                    yield
                return
        if time.monotonic() > end:
            lock = named(os.path.join(workspace, busy) + ".lock")
            raise KeysBusy(f"another process writes {busy!r} and did not end ({lock}): stop it and try again; nothing was written")
        time.sleep(LET_THEM_GO_ON)

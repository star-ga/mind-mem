"""The key check value of a sealed workspace: which key the workspace seals under.

``salt.check`` beside the salt holds the salt and an HMAC, under the
workspace's MAC key, of a fixed label and that salt. A new salt gets its check
value when it is made, and a passphrase rotation writes the incoming value
just before the incoming salt. Before a manager seals a file or appends a
sealed line, :func:`problem` checks that the manager's salt is the salt on
disk and that its key gives the stored check value. A manager made before a
rotation, one made after it with the outgoing passphrase, and one with any
other passphrase are refused, and nothing is sealed.

A rotation holds the workspace's rotation lock (:func:`rotation_lock`) from
its first read to its last key write. A seal takes it first (:func:`sealing`),
then the file's lock, and checks the key under both, so a seal that comes while
a rotation runs waits for it and is then refused. A seal that waits longer than
the lock's timeout is refused too, and nothing is sealed.

Limits: a workspace whose salt was made before the check value existed, or
whose first manager stopped between writing the salt and writing its check
value, has none until its next rotation, and there only the salt is compared. A check
value whose salt is not the salt on disk is what a rotation that stopped
between its two key writes leaves; there too only the salt is compared until
the rotation is run again.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import os
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any

from .file_share import open_bytes
from .mind_filelock import FileLock, LockTimeout

CHECK_NAME = "salt.check"
ROTATION_LOCK = "rotation"
_LABEL = b"mind-mem workspace key check"
_HELD: ContextVar[frozenset[str]] = ContextVar("mind_mem_rotation_locks_held", default=frozenset())


class WorkspaceKeyError(ValueError):
    """A manager that does not hold the workspace's key now was asked to seal."""


def value(salt: bytes, mac_key: bytes) -> bytes:
    """The check value of the key whose MAC key is *mac_key*, under *salt*."""
    return salt + hmac.new(mac_key, _LABEL + salt, hashlib.sha256).digest()


def write(keys_dir: str, salt: bytes, mac_key: bytes) -> None:
    """Store the check value of *mac_key* under *salt* beside the salt, as the salt is written."""
    from .encryption import _write_key_material

    _write_key_material(os.path.join(keys_dir, CHECK_NAME), value(salt, mac_key))


def problem(em: Any) -> str | None:
    """Why the manager *em* may not seal now, or None when it holds the workspace's key."""
    try:
        with open_bytes(os.path.join(em._keys_dir, "salt")) as fh:
            current = fh.read()
    except OSError as exc:
        return f"the workspace key cannot be read ({type(exc).__name__}); nothing was sealed"
    if current != em._salt:
        return (
            "the passphrase was rotated after this manager was made: open the workspace again with the new passphrase; nothing was sealed"
        )
    try:
        with open_bytes(os.path.join(em._keys_dir, CHECK_NAME)) as fh:
            stored = fh.read()
    except FileNotFoundError:
        return None  # keys made before the check value existed: the salt was compared
    except OSError as exc:
        return f"the workspace key check cannot be read ({type(exc).__name__}); nothing was sealed"
    if stored[: len(current)] != current:
        return None  # a rotation stopped between its two key writes: the salt was compared
    if not hmac.compare_digest(stored, value(current, em._mac_key)):
        return "this manager's passphrase is not the workspace's passphrase: open the workspace with its passphrase; nothing was sealed"
    return None


@contextlib.contextmanager
def rotation_lock(keys_dir: str, refusal: str | None = None) -> Iterator[None]:
    """Hold the rotation lock of the keys in *keys_dir*; a holder in this context takes it again at no cost.

    A wait that runs out raises :class:`LockTimeout`, or :class:`WorkspaceKeyError` with *refusal* when one is given.
    """
    path = os.path.realpath(os.path.join(keys_dir, ROTATION_LOCK))
    if path in _HELD.get():
        yield
        return
    lock = FileLock(path)
    try:
        lock.acquire()
    except LockTimeout as exc:
        if refusal is None:
            raise
        raise WorkspaceKeyError(refusal) from exc
    token = _HELD.set(_HELD.get() | {path})
    try:
        yield
    finally:
        _HELD.reset(token)
        lock.release()


def sealing(em: Any) -> contextlib.AbstractContextManager[None]:
    """Wait for a running rotation of the workspace of the manager *em*, and keep the next one out while this seal runs."""
    return rotation_lock(em._keys_dir, "a passphrase rotation of this workspace is still running: try again later; nothing was sealed")


def held(em: Any) -> bool:
    """Whether this context holds the rotation lock of the workspace of the manager *em* (inside :func:`sealing`)."""
    return os.path.realpath(os.path.join(em._keys_dir, ROTATION_LOCK)) in _HELD.get()


def refuse(em: Any) -> None:
    """Raise :class:`WorkspaceKeyError` when the manager *em* does not hold the workspace's key now."""
    message = problem(em)
    if message is not None:
        raise WorkspaceKeyError(message)


__all__ = ["CHECK_NAME", "ROTATION_LOCK", "WorkspaceKeyError", "held", "problem", "refuse", "rotation_lock", "sealing", "value", "write"]

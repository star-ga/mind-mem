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

The check value is written under the lock of the salt file. A missing one (a
workspace whose salt was made before the check value existed) is made at the
next seal, after this manager opened a sealed file of the workspace, or at once
when there is none. A check value of the wrong length refuses. One whose salt is
not the salt on disk refuses too: with a pending rotation (``salt.next``) it is what
a rotation leaves that stopped between its two key writes. No key can be checked
then, so nothing is sealed until that rotation is run again and ends.

The order of the locks: the rotation lock first, then the lock of any file of
the workspace. A writer that holds the lock of a file of the workspace and asks
for the rotation lock is refused (:class:`WorkspaceKeyError`), so the rotation and
a writer never wait for each other.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import hmac
import os
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any

from .file_share import open_bytes
from .lock_owner import named
from .mind_filelock import FileLock, LockTimeout
from .storage.refusal import StoreRefused

CHECK_NAME = "salt.check"
ROTATION_LOCK = "rotation"
_LABEL = b"mind-mem workspace key check"
_HELD: ContextVar[frozenset[str]] = ContextVar("mind_mem_rotation_locks_held", default=frozenset())


class WorkspaceKeyError(StoreRefused, ValueError):
    """A manager that does not hold the workspace's key now was asked to seal.

    It is a refusal of the store, so each door answers it with its cause: ``keys_changed`` (the default: a restore or a
    rotation runs, or changed the keys), ``decrypt_failed`` (another passphrase) or ``start_failed`` (damaged records).
    """

    def __init__(self, message: str, *, cause: str = "keys_changed", workspace: str = "") -> None:
        super().__init__(message, cause=cause, workspace=workspace)


class _Why(str):
    """The text of a refusal and its cause."""

    cause: str

    def __new__(cls, text: str, cause: str) -> _Why:
        why = super().__new__(cls, text)
        why.cause = cause
        return why


def value(salt: bytes, mac_key: bytes) -> bytes:
    """The check value of the key whose MAC key is *mac_key*, under *salt*."""
    return salt + hmac.new(mac_key, _LABEL + salt, hashlib.sha256).digest()


def write(keys_dir: str, salt: bytes, mac_key: bytes, *, only_new: bool = False) -> None:
    """Store the check value of *mac_key* under *salt* beside the salt, under the lock of the salt file.

    With *only_new* it is written only while *salt* is still the salt on disk and no check value exists: a manager
    that minted the salt never puts a stale value over the one that a rotation wrote meanwhile.
    """
    from .encryption import _write_key_material

    salt_path, check_path = os.path.join(keys_dir, "salt"), os.path.join(keys_dir, CHECK_NAME)
    with FileLock(salt_path):
        if only_new:
            with open_bytes(salt_path) as fh:
                if fh.read() != salt or os.path.exists(check_path):
                    return
        _write_key_material(check_path, value(salt, mac_key))


def problem(em: Any) -> _Why | None:
    """Why the manager *em* may not seal now, or None when it holds the workspace's key."""
    try:
        with open_bytes(os.path.join(em._keys_dir, "salt")) as fh:
            current = fh.read()
    except OSError as exc:
        return _Why(f"the workspace key cannot be read ({type(exc).__name__}); nothing was sealed", "start_failed")
    if current != em._salt:
        return _Why(
            "the passphrase was rotated after this manager was made: open the workspace again with the new one; nothing was sealed",
            "keys_changed",
        )
    try:
        with open_bytes(os.path.join(em._keys_dir, CHECK_NAME)) as fh:
            stored = fh.read()
    except FileNotFoundError:
        return None  # keys made before the check value existed: refuse() makes it before the seal
    except OSError as exc:
        return _Why(f"the workspace key check cannot be read ({type(exc).__name__}); nothing was sealed", "start_failed")
    if len(stored) != len(current) + hashlib.sha256().digest_size:
        return _Why(
            f"the workspace key check is damaged ({len(stored)} bytes): restore {CHECK_NAME} from a backup; nothing was sealed",
            "start_failed",
        )
    if stored[: len(current)] != current:
        if os.path.exists(os.path.join(em._keys_dir, "salt.next")):
            return _Why(
                "a passphrase rotation stopped just before its last key write: run it again with the same new passphrase, "
                "then repeat this; nothing was sealed",
                "keys_changed",
            )
        return _Why(
            "the workspace key check names another salt and no rotation is pending: restore the key folder; nothing was sealed",
            "start_failed",
        )
    if not hmac.compare_digest(stored, value(current, em._mac_key)):
        return _Why(
            "this manager's passphrase is not the workspace's passphrase: open the workspace with its passphrase; nothing was sealed",
            "decrypt_failed",
        )
    return None


@contextlib.contextmanager
def rotation_lock(keys_dir: str, refusal: str | None = None, *, wait: float = 10.0) -> Iterator[None]:
    """Hold the rotation lock of the keys in *keys_dir*; a holder in this context takes it again at no cost.

    A writer that may not write the key folder holds the lock beside that folder instead (:func:`beside`), and a change of
    the keys holds both (:func:`change_lock`), so a read-only key folder does not refuse a write.

    A wait of more than *wait* seconds raises :class:`LockTimeout`, or :class:`WorkspaceKeyError` with *refusal* when one is given.
    """
    path = os.path.realpath(os.path.join(keys_dir, ROTATION_LOCK))
    if path in _HELD.get():
        yield
        return
    _lock_order(keys_dir)
    try:
        lock = _acquired(FileLock(path, timeout=wait), FileLock(beside(keys_dir), timeout=wait))
    except LockTimeout as exc:
        if refusal is None:
            raise
        why, _, end = refusal.partition(":")
        raise WorkspaceKeyError(f"{why} ({named(path + '.lock')}):{end}", workspace=os.path.dirname(os.path.realpath(keys_dir))) from exc
    token = _HELD.set(_HELD.get() | {path})
    try:
        yield
    finally:
        _HELD.reset(token)
        lock.release()


@contextlib.contextmanager
def change_lock(keys_dir: str, *, wait: float = 10.0) -> Iterator[None]:
    """Hold both locks of the keys in *keys_dir*: a rotation or a restore changes them, and no writer runs beside it."""
    with rotation_lock(keys_dir, wait=wait), contextlib.ExitStack() as held:
        with contextlib.suppress(PermissionError):  # this user writes in the key folder, and nobody can write beside it
            held.enter_context(FileLock(beside(keys_dir), timeout=wait))
        yield


def beside(keys_dir: str) -> str:
    """The lock path beside the key folder, for a writer that may not write in it."""
    return os.path.realpath(keys_dir) + "." + ROTATION_LOCK


def _acquired(lock: FileLock, other: FileLock) -> FileLock:
    """*lock*, or *other* when this user may not write the folder of *lock*, acquired."""
    try:
        lock.acquire()
        return lock
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
    if os.path.lexists(lock.lock_path):  # a rotation runs: its lock is there, and this user cannot take it over
        raise LockTimeout(named(lock.lock_path))
    other.acquire()
    return other


def _lock_order(keys_dir: str) -> None:
    """Refuse a rotation lock asked for while this thread holds the lock of a file of the workspace (a corpus file or a
    file of sealed lines): the rotation takes those locks after its own, so the two would wait for each other."""
    from .mind_filelock import held_paths

    root = os.path.dirname(os.path.realpath(keys_dir))
    first = sorted(
        os.path.relpath(os.path.realpath(p), root)
        for p in held_paths()
        if os.path.realpath(p).startswith(root + os.sep) and p.endswith((".md", ".jsonl"))
    )
    if first:
        why = "the rotation lock must be taken before the lock of a file; held first: " + ", ".join(first)
        raise WorkspaceKeyError(why, cause="start_failed")


def holds(em: Any) -> bool:
    """True when this context holds the rotation lock of the workspace of the manager *em* (see :func:`sealing`)."""
    return is_held(em._keys_dir)


def is_held(keys_dir: str) -> bool:
    """True when this context holds the rotation lock of the keys in *keys_dir*."""
    return os.path.realpath(os.path.join(keys_dir, ROTATION_LOCK)) in _HELD.get()


def sealing(em: Any) -> contextlib.AbstractContextManager[None]:
    """Wait for a running rotation of the workspace of the manager *em*, and keep the next one out while this seal runs."""
    return rotation_lock(em._keys_dir, "a passphrase rotation of this workspace is still running: try again later; nothing was sealed")


def refuse(em: Any) -> None:
    """Raise :class:`WorkspaceKeyError` when the manager *em* does not hold the workspace's key now.

    A missing check value is made here, before the seal: after *em* opened a sealed file of the workspace, or at
    once when the workspace has none. A sealed file that *em* cannot open refuses, and nothing is written.
    """
    message, workspace = problem(em), os.path.dirname(em._keys_dir)
    if message is not None:
        raise WorkspaceKeyError(message, cause=message.cause, workspace=workspace)
    if not os.path.exists(os.path.join(em._keys_dir, CHECK_NAME)):
        sample = _a_sealed_file(workspace)
        if sample is not None:
            try:
                em.decrypt_file(sample)
            except (OSError, ValueError) as exc:
                raise WorkspaceKeyError(
                    f"this manager's passphrase does not open {os.path.basename(sample)!r} of the workspace; nothing was sealed",
                    cause="decrypt_failed",
                    workspace=workspace,
                ) from exc
        with contextlib.suppress(PermissionError):  # a read-only key folder: the key is looked at again before the next seal
            write(em._keys_dir, em._salt, em._mac_key, only_new=True)


def _a_sealed_file(root: str) -> str | None:
    """One sealed corpus file under *root* (a ``.md`` file that opens with the ciphertext magic), or None."""
    from .encryption import _MAGIC, has_magic

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(f for f in filenames if f.endswith(".md")):
            with contextlib.suppress(OSError), open_bytes(os.path.join(dirpath, name)) as fh:
                if has_magic(fh.read(len(_MAGIC))):
                    return os.path.join(dirpath, name)
    return None


__all__ = [
    "CHECK_NAME",
    "ROTATION_LOCK",
    "WorkspaceKeyError",
    "beside",
    "change_lock",
    "holds",
    "is_held",
    "problem",
    "refuse",
    "rotation_lock",
    "sealing",
    "value",
    "write",
]

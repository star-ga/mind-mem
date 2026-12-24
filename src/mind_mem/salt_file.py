# Copyright 2026 STARGA, Inc.
"""The salt of a workspace: read where it is there, made where there is none and nothing is sealed.

The salt is half the key material and cannot be recovered from anything else. A salt that is there is read with no lock,
so a key folder that this user cannot write opens for a read. Only a start that finds none takes the lock of the salt,
and under it looks for the salt again, looks for sealed files and makes the salt. So of several first starts at once one
makes the salt and each other one reads it, also when the first one sealed a file in the meantime.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable

from . import sealed_presence
from .file_share import open_bytes
from .mind_filelock import FileLock
from .observability import get_logger

__all__ = ["SALT_SIZE", "load_or_make", "read_salt"]

_log = get_logger("salt_file")

SALT_SIZE = 32
#: How long a first start waits for another one. That one holds the lock while it looks through the whole workspace.
OTHER_START_WAIT = 300.0


def read_salt(path: str) -> bytes | None:
    """The salt in the file *path*, or ``None`` when there is none. It is written whole, so this takes no lock.

    Raises:
        ValueError: the file has the wrong length.
        OSError: the file is there and cannot be read.
    """
    if not os.path.isfile(path):
        return None
    try:
        with open_bytes(path) as handle:
            salt = handle.read()
    except FileNotFoundError:
        return None
    if len(salt) == SALT_SIZE:
        return salt
    _log.error("encryption_salt_corrupt", path=path, expected_bytes=SALT_SIZE, actual_bytes=len(salt))
    raise ValueError(
        f"salt file {path!r} is {len(salt)} bytes, expected {SALT_SIZE}: refusing to overwrite key material, "
        "which would make every already-encrypted file permanently unreadable. Restore the file "
        "from backup, or delete it if nothing was encrypted under it."
    )


def load_or_make(workspace: str, keys_dir: str, made: Callable[[], object] = bool) -> bytes:
    """The salt of *workspace*; a new one when none exists and nothing in the workspace needs the one that is gone.

    Replacing a damaged salt, or making one where it went missing over sealed content, destroys every ciphertext *and*
    disguises the loss: each later ``decrypt`` reports tampering. Both are refused and name the file, and a refusal leaves
    nothing behind. A new key folder is owner-only (0700, whatever the umask); one that exists keeps its mode. *made* is
    called when this start made the salt.

    Raises:
        ValueError: the salt file has the wrong length; :class:`~mind_mem.sealed_presence.SaltMissing` or
            :class:`~mind_mem.sealed_presence.WorkspaceUnreadable` when it is absent and must not be made.
        OSError: a salt must be made and the key folder cannot be written.
    """
    path = os.path.join(keys_dir, "salt")
    for _ in range(100):
        if (salt := read_salt(path)) is not None:
            return salt
        lock, new = FileLock(path, timeout=OTHER_START_WAIT), not os.path.lexists(keys_dir)
        try:
            _make_folder(keys_dir, new)
            lock.acquire()
        except FileNotFoundError:
            continue  # another start made the folder, refused and took it away again
        except OSError as exc:
            if new:  # a lost key folder is the cause to name, not the mode of the folder above it
                sealed_presence.refuse_if_sealed(workspace, keys_dir, path)
            raise _cannot_write(keys_dir, exc) from exc
        try:
            if (salt := read_salt(path)) is None:
                sealed_presence.refuse_if_sealed(workspace, keys_dir, path)
                new = False
                salt = _make(keys_dir, path)
                made()
        finally:
            lock.release()
            if new and salt is None:  # refused
                with contextlib.suppress(OSError):  # not empty: another start is in it
                    os.rmdir(keys_dir)
        return salt
    raise _cannot_write(keys_dir, FileNotFoundError(2, "the folder is gone each time that it was made"))


def _make_folder(keys_dir: str, new: bool) -> None:
    os.makedirs(keys_dir, mode=0o700, exist_ok=True)
    if new:
        with contextlib.suppress(OSError):  # nosec B110 — best-effort on filesystems w/o chmod
            os.chmod(keys_dir, 0o700)


def _make(keys_dir: str, path: str) -> bytes:
    from .encryption import _write_key_material

    salt = os.urandom(SALT_SIZE)
    try:
        with contextlib.suppress(FileNotFoundError):
            os.remove(path + ".check")  # it names the salt that is gone, and would refuse each write under the new one
        _write_key_material(path, salt)
    except OSError as exc:
        raise _cannot_write(keys_dir, exc) from exc
    _log.info("encryption_salt_created")
    return salt


def _cannot_write(keys_dir: str, exc: OSError) -> OSError:
    return OSError(f"key folder {keys_dir!r} cannot be written, so no salt can be made: {exc}")

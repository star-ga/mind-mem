# Copyright 2026 STARGA, Inc.
"""The change of the passphrase of a sealed workspace. No stop at any point loses a file.

The order on disk:

1. Each sealed file of the workspace is found and opened. One that the caller did not name, one that does not open and a
   folder that cannot be read stop the rotation, and nothing is written.
2. The new seal of each file is written beside it (``<file>.<16 hex digits>.rotate.tmp``) and flushed to the disk.
3. ``salt.next`` goes into the key folder, flushed: the new salt, a check value of the new passphrase, and the keys of the
   old one, sealed with the new ones. From here on the new passphrase opens every file, old or new.
4. The list of the sealed files takes the new bytes beside the old ones (:mod:`mind_mem.sealed_list`). Each file is
   replaced. The folders are flushed.
5. The new salt takes the place of ``salt``, the list keeps the new bytes only, and ``salt.next`` goes.

A stop before step 3 leaves the workspace as it was. A stop after it leaves files under both passphrases. The next start
with the new passphrase carries the rotation to its end (:func:`end_a_stopped_one`); the old passphrase opens the files
that were not replaced yet, and says for the others what to do. A rotation that is run again with the same new passphrase
does the same. One to a third passphrase is refused.

A start that cannot write (a folder that is read only, a file outside of the workspace that is not there) reads and writes
with the keys that it has, and the next one tries again.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .aside import ASIDE_DIR
from .file_share import open_bytes, replace_file
from .key_guard import KeysBusy, exclusive, is_mine
from .mind_filelock import FileLock
from .observability import get_logger, metrics

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .encryption import EncryptionManager

__all__ = ["PENDING", "Pending", "RotationStopped", "end_a_stopped_one", "read_pending", "rotate", "sealed_files"]

_log = get_logger("key_rotation")

PENDING = "salt.next"
_LABEL = b"mind-mem pending rotation"
#: The temporary file of a rotation, and the one of a write that stopped before its replace: that write was not answered.
_TEMP = re.compile(r".+\.[0-9a-f]{16}\.rotate\.tmp|\.enc-[a-z0-9_]{8}\.tmp")
#: How long a start waits for the writers before it leaves the end of a stopped rotation to the next start.
START_WAIT = 5.0

Keys = tuple[bytes, bytes]  # the key of the MAC, the key of the stream


class RotationStopped(RuntimeError):
    """The rotation did not end. No file is lost: the new passphrase opens all of them."""


@dataclass(frozen=True)
class Pending:
    """What ``salt.next`` holds, opened with the new passphrase."""

    salt: bytes
    new: Keys
    old: Keys
    #: The files outside of the workspace that the rotation was given: no walk finds them.
    outside: tuple[str, ...] = ()


def _check_value(keys: Keys) -> bytes:
    return hmac.new(keys[0], _LABEL, hashlib.sha256).digest()


def _pending_bytes(pending: Pending) -> bytes:
    from .encryption import _seal_with

    held = json.dumps({"mac": pending.old[0].hex(), "stream": pending.old[1].hex(), "outside": list(pending.outside)})
    return pending.salt + _check_value(pending.new) + _seal_with(pending.new, held.encode("utf-8"))


def read_pending(data: bytes, passphrase: str) -> Pending | None:
    """The rotation that *data*, the bytes of ``salt.next``, tells of; ``None`` when *passphrase* is not its new one."""
    from .encryption import _SALT_SIZE, _derive_pair, _open_with

    size = _SALT_SIZE + hashlib.sha256().digest_size
    if len(data) <= size:
        return None
    new = _derive_pair(passphrase, data[:_SALT_SIZE])
    if not hmac.compare_digest(data[_SALT_SIZE:size], _check_value(new)):
        return None
    held = _open_with(new, data[size:])
    if held is None:
        return None
    said = json.loads(held)
    return Pending(data[:_SALT_SIZE], new, (bytes.fromhex(said["mac"]), bytes.fromhex(said["stream"])), tuple(said["outside"]))


def pending_bytes_of(keys_dir: str) -> bytes | None:
    """The bytes of ``salt.next`` in *keys_dir*, or ``None`` when no rotation stands there."""
    try:
        with open_bytes(os.path.join(keys_dir, PENDING)) as handle:
            return handle.read()
    except FileNotFoundError:
        return None


def sealed_files(root: str) -> tuple[list[str], list[str]]:
    """The real path of each sealed file below *root*, and the temporary files that a stopped rotation left there.

    A folder with keys of its own is another workspace, and so is what a restore moved aside. A link is followed, once.

    Raises:
        RuntimeError: a file or a folder cannot be read, so nobody knows whether it holds a sealed file.
    """
    from .encryption import _MAGIC, has_magic
    from .sealed_presence import has_own_keys
    from .sealed_set import KEYS_DIR

    found: dict[str, None] = {}
    temps: list[str] = []
    unreadable: list[str] = []
    seen: set[str] = set()

    def failed(exc: OSError) -> None:
        if not isinstance(exc, FileNotFoundError):
            unreadable.append(f"{os.path.relpath(str(exc.filename or root), root)} ({type(exc).__name__})")

    for folder, dirs, names in os.walk(root, onerror=failed, followlinks=True):
        real_folder = os.path.realpath(folder)
        if real_folder in seen or (folder != root and has_own_keys(folder)):
            dirs[:] = []
            continue
        seen.add(real_folder)
        dirs[:] = sorted(d for d in dirs if d != KEYS_DIR and not (folder == root and d in (ASIDE_DIR, "lost+found")))
        for name in sorted(names):
            path = os.path.join(folder, name)
            real = os.path.realpath(path)
            if real in found or not os.path.isfile(real):
                continue
            try:
                with open_bytes(real) as handle:
                    head = handle.read(len(_MAGIC))
            except FileNotFoundError:
                continue
            except OSError as exc:
                unreadable.append(f"{os.path.relpath(path, root)} ({type(exc).__name__})")
                continue
            if _TEMP.fullmatch(name) and _MAGIC.startswith(head) and not os.path.islink(path):  # a stop can cut it short
                temps.append(path)
            elif has_magic(head):
                found[real] = None
    if unreadable:
        raise RuntimeError(
            "key rotation refused: these paths cannot be read, and a sealed file in them would be left under a key that no "
            f"passphrase opens; nothing was written: {', '.join(unreadable)}"
        )
    return list(found), temps


def _unique(paths: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(os.path.realpath(path) for path in paths))


def _stage(manager: EncryptionManager, path: str, pending: Pending) -> tuple[bytes, str] | None:
    """Write the new seal of *path* beside it: the bytes that it was made from and the new file. None when nothing is to do."""
    from .encryption import _form_with, _seal_with, has_magic

    with open_bytes(path) as handle:
        data = handle.read()
    plain, bound = manager._open(data) if has_magic(data) else (data, None)
    if (why := manager._files.problem(path, data, bound)) is not None:
        raise ValueError(f"{why}: a new seal would make it look like yours")
    if _form_with(pending.new[0], data) is not None:
        return None  # it was replaced before the stop
    name = bound or manager._files.name(path)  # a copy in a snapshot keeps the path of its file
    fresh = f"{path}.{secrets.token_hex(8)}.rotate.tmp"
    mode = os.stat(path).st_mode & 0o777
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(fresh, flags, mode), "wb") as handle:
            if hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), mode)  # the mode of the file that it replaces, whatever the umask is
            handle.write(_seal_with(pending.new, plain, name))
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        _drop([fresh])
        raise
    return data, fresh


def _drop(paths: Iterable[str]) -> None:
    for path in paths:
        with contextlib.suppress(OSError):
            os.remove(path)


def _stage_all(manager: EncryptionManager, paths: list[str], pending: Pending) -> dict[str, tuple[bytes, str]]:
    staged: dict[str, tuple[bytes, str]] = {}
    try:
        for path in paths:
            try:
                made = _stage(manager, path, pending)
            except (OSError, ValueError) as exc:
                _log.error("key_rotation_decrypt_failed", path=path, error=str(exc))
                raise RuntimeError(f"key rotation aborted: decrypt failed for {path!r}: {exc}{_earlier_stop(manager._keys_dir)}") from exc
            if made is not None:
                staged[path] = made
    except BaseException:
        _drop(fresh for _data, fresh in staged.values())
        raise
    return staged


def _digest_of(path: str) -> str:
    from .sealed_list import digest

    with open_bytes(path) as handle:
        return digest(handle.read())


def _earlier_stop(keys_dir: str) -> str:
    """What to do when a rotation of an earlier version stopped here: it kept no trace of its new salt."""
    try:
        with open_bytes(os.path.join(keys_dir, "salt.previous")) as previous, open_bytes(os.path.join(keys_dir, "salt")) as salt:
            if previous.read() != salt.read():
                return ""
    except OSError:
        return ""
    return (
        ". A rotation of mind-mem 5.0.6 or older stopped part way here and did not keep its new salt: restore the files that do "
        "not open from a backup, then delete salt.previous from the key folder"
    )


def _replace_all(manager: EncryptionManager, staged: dict[str, tuple[bytes, str]], pending: Pending) -> None:
    """Put each staged file in its place. A file that somebody wrote since is staged again: that write is not lost."""
    from .encryption import _fsync_dir

    for path, (source, fresh) in sorted(staged.items()):
        with FileLock(path):
            with open_bytes(path) as handle:
                changed = handle.read() != source
            if changed:
                _drop([fresh])
                again = _stage(manager, path, pending)
                if again is None:
                    continue
                fresh = again[1]
                manager._files.expect({path: _digest_of(fresh)})
            try:
                replace_file(fresh, path)
            except BaseException:
                _drop([fresh])
                raise
    for folder in sorted({os.path.dirname(path) for path in staged}):
        _fsync_dir(folder)  # each new file is on the disk before the new salt is


def _finish(manager: EncryptionManager, passphrase: str, pending: Pending, staged: dict[str, tuple[bytes, str]]) -> None:
    """Steps 4 and 5. ``salt.next`` is on the disk."""
    from .encryption import _fsync_dir, _write_key_material

    keys_dir = manager._keys_dir
    if manager._pair != pending.new:
        manager._others = [pending.new]  # the list opens under both passphrases until the new salt is there
    manager._files.expect({path: _digest_of(fresh) for path, (_data, fresh) in staged.items()})
    _replace_all(manager, staged, pending)
    _write_key_material(os.path.join(keys_dir, "salt"), pending.salt)
    manager._others = []
    manager._take_keys(passphrase, pending.salt, pending.new)
    manager._files.settle()  # and from here under the new one only
    for name in ("salt.previous", PENDING):  # the first one: a rotation of an earlier version that stopped
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(keys_dir, name))
    _fsync_dir(keys_dir)


def _all_old(paths: Iterable[str], pending: Pending) -> bool:
    """True when no file of *paths* has the new seal. A file that cannot be read has it, for all that is known."""
    from .encryption import _open_with

    try:
        for path in paths:
            with open_bytes(path) as handle:
                if _open_with(pending.new, handle.read()) is not None:
                    return False
    except OSError:
        return False
    return True


def _files_to_seal(manager: EncryptionManager, named: list[str] | None) -> tuple[list[str], list[str]]:
    """The files of this rotation, and those of them that are outside of the workspace."""
    root = manager.workspace
    found, temps = sealed_files(root)
    if named is None:
        named = found
    if missing := sorted(set(found) - set(named)):
        raise RuntimeError(
            "key rotation refused: these sealed files are not among the files that it was given, and no passphrase would open "
            "them after it; nothing was written: " + ", ".join(os.path.relpath(path, root) for path in missing)
        )
    _drop(temps)  # each one is a second copy of a file that is there
    return named, [path for path in named if not path.startswith(root + os.sep)]


def rotate(manager: EncryptionManager, new_passphrase: str, file_paths: list[str] | None) -> int:
    """Seal every sealed file of the workspace of *manager* with *new_passphrase*; returns the number of files sealed again.

    *file_paths* names them all, and can name plain files and files outside of the workspace, which are sealed too. With
    ``None`` they are the sealed files that are there.

    Raises:
        RuntimeError: refused, and nothing was changed.
        RotationStopped: it stopped part way. Open the workspace with the new passphrase: that ends it.
    """
    from .encryption import _SALT_SIZE, _derive_pair, _write_key_material

    keys_dir = manager._keys_dir
    named = None if file_paths is None else _unique(file_paths)
    with exclusive(manager.workspace, [keys_dir]):
        there = pending_bytes_of(keys_dir)
        if there is not None and there[:_SALT_SIZE] != manager._salt:
            pending = read_pending(there, new_passphrase)
            if pending is None:
                raise RuntimeError(
                    "key rotation refused: a rotation to another new passphrase stopped part way. Open the workspace with that "
                    "passphrase, or run the rotation to it again: both end it"
                )
        else:
            salt = os.urandom(_SALT_SIZE)
            pending, there = Pending(salt, _derive_pair(new_passphrase, salt), manager._pair), None
        named, outside = _files_to_seal(manager, named)
        if there is None:
            pending = Pending(pending.salt, pending.new, pending.old, tuple(outside))
        else:
            named += [path for path in pending.outside if path not in named and _is_there(path)]
        staged = _stage_all(manager, named, pending)
        next_path = os.path.join(keys_dir, PENDING)
        try:
            if there is None:
                _write_key_material(next_path, _pending_bytes(pending))
            _finish(manager, new_passphrase, pending, staged)
        except BaseException as exc:
            _drop(fresh for _data, fresh in staged.values())
            if there is None and _all_old(staged, pending) and _salt_of(keys_dir) not in (pending.salt, None):
                _drop([next_path])  # nothing was changed: the workspace is as it was
                manager._others = []
                raise
            manager._others = [pending.new, pending.old]
            if not isinstance(exc, Exception):
                raise
            raise RotationStopped(
                "key rotation stopped part way. No file is lost: open the workspace with the new passphrase, which ends the "
                f"rotation, or run it again with the same new passphrase ({type(exc).__name__}: {exc})"
            ) from exc
    _log.info("key_rotation_complete", files=len(staged))
    metrics.inc("key_rotations")
    return len(staged)


def _is_there(path: str) -> bool:
    """False, and said in the log, when *path* is gone since the first run of a rotation that is run again."""
    if not os.path.isfile(path):
        _log.warning("key_rotation_file_gone", path=path)
        return False
    return True


def _salt_of(keys_dir: str) -> bytes | None:
    try:
        with open_bytes(os.path.join(keys_dir, "salt")) as handle:
            return handle.read()
    except OSError:
        return None


def end_a_stopped_one(manager: EncryptionManager) -> None:
    """At a start: take up the rotation that ``salt.next`` tells of, when the passphrase of *manager* is its new one."""
    from .encryption import _SALT_SIZE

    data = pending_bytes_of(manager._keys_dir)
    if data is None:
        return
    pending = None if data[:_SALT_SIZE] == manager._salt else read_pending(data, manager._passphrase)
    if pending is None:
        return  # the end of a rotation left it, and the next one takes it away; or this is the old passphrase
    manager._take_keys(manager._passphrase, manager._salt, pending.new)
    manager._others = [pending.old]
    if is_mine(manager._keys_dir):
        return  # a restore put these keys in place and its files are still on their way: the next start ends the rotation
    try:
        with exclusive(manager.workspace, [manager._keys_dir], wait=START_WAIT):
            if pending_bytes_of(manager._keys_dir) != data:
                raise KeysBusy("another process ended the rotation or began one")
            files, _outside = _files_to_seal(manager, None)
            staged = _stage_all(manager, [*files, *pending.outside], pending)
            try:
                _finish(manager, manager._passphrase, pending, staged)
            finally:
                _drop(fresh for _data, fresh in staged.values())
        _log.info("stopped_key_rotation_ended", files=len(staged))
    except (OSError, RuntimeError) as exc:  # it reads and writes with both keys until a start can end it
        _log.warning("stopped_key_rotation_not_ended", reason=f"{type(exc).__name__}: {exc}")
        if (now := _salt_of(manager._keys_dir)) == pending.salt:
            manager._salt = now

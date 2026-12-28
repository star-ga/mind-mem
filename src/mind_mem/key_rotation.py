# Copyright 2026 STARGA, Inc.
"""The change of the passphrase of a sealed workspace. No stop at any point loses a file.

The order on disk:

1. Each sealed file of the workspace is found and opened. One that the caller did not name, one that does not open, a
   folder that cannot be read and a file of the list that was not found stop the rotation, and nothing is written.
2. The new seal of each file is written beside it (``<file>.<16 hex digits>.rotate.tmp``) and flushed to the disk.
3. ``salt.next`` goes into the key folder, flushed: the new salt, a check value of the new passphrase, and the keys of the
   old one, sealed with the new ones. From here on the new passphrase opens every file, old or new.
4. The list of the sealed files takes the new bytes beside the old ones (:mod:`mind_mem.sealed_list`). Each file is
   replaced. The folder of each file is flushed, also of one that an earlier run replaced.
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
import hmac
import os
import secrets
from collections.abc import Iterable
from typing import TYPE_CHECKING

from .backup_keys import names_of
from .durable import flush_folder
from .file_share import open_bytes, replace_file
from .key_guard import KeysBusy, exclusive, is_mine
from .key_pending import PENDING, Pending, bytes_of, check_value, outside_in_words, outside_of, pending_bytes_of, put_aside, read_pending
from .mind_filelock import FileLock
from .observability import get_logger, metrics
from .sealed_walk import Unreadable, not_reached, walked
from .shared_store import set_mode, take_group

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .encryption import EncryptionManager

__all__ = ["PENDING", "Pending", "RotationStopped", "end_a_stopped_one", "read_pending", "rotate"]

_log = get_logger("key_rotation")

#: How long a start waits for the writers before it leaves the end of a stopped rotation to the next start.
START_WAIT = 5.0


class RotationStopped(RuntimeError):
    """The rotation did not end. No file is lost: the new passphrase opens all of them."""


def _unique(paths: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(os.path.realpath(path) for path in paths))


def _stage(manager: EncryptionManager, path: str, pending: Pending, *, any_text: bool = False) -> tuple[bytes, str] | None:
    """Write the new seal of *path* beside it: the bytes that it was made from and the new file. None when nothing is to do.

    With *any_text* a plain text is taken as it is: the file was plain and on no list when the rotation began.
    """
    from .encryption import _form_with, _seal_with, has_magic

    with open_bytes(path) as handle:
        data = handle.read()
    plain, bound = manager._open(data) if has_magic(data) else (data, None)
    if not (any_text and not has_magic(data)) and (why := manager._files.problem(path, data, bound)) is not None:
        raise ValueError(f"{why}: a new seal would make it look like yours")
    if _form_with(pending.new[0], data) is not None:
        return None  # it was replaced before the stop
    name = bound or manager._files.name(path)  # a copy in a snapshot keeps the path of its file
    fresh = f"{path}.{secrets.token_hex(8)}.rotate.tmp"
    mode = os.stat(path).st_mode & 0o777
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(fresh, flags, mode), "wb") as handle:
            set_mode(
                handle.fileno(), take_group(handle.fileno(), mode, os.stat(path).st_gid)
            )  # the mode of the file that it replaces, whatever the umask is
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


def _replace_all(manager: EncryptionManager, staged: dict[str, tuple[bytes, str]], pending: Pending, plain: set[str]) -> None:
    """Put each staged file in its place. A file that somebody wrote since is staged again: that write is not lost.

    *plain*: the files that were plain and on no list.
    """
    for path, (source, fresh) in sorted(staged.items()):
        with FileLock(path):
            with open_bytes(path) as handle:
                changed = handle.read() != source
            if changed:
                _drop([fresh])
                again = _stage(manager, path, pending, any_text=path in plain)
                if again is None:
                    continue
                fresh = again[1]
                manager._files.expect({path: _digest_of(fresh)})
            try:
                replace_file(fresh, path)
            except BaseException:
                _drop([fresh])
                raise


def _finish(
    manager: EncryptionManager, passphrase: str, pending: Pending, staged: dict[str, tuple[bytes, str]], files: Iterable[str]
) -> None:
    """Steps 4 and 5. ``salt.next`` is on the disk. *files*: each file of the rotation, also one that a first run replaced."""
    from .encryption import _write_key_material, has_magic

    keys_dir = manager._keys_dir
    if manager._pair != pending.new:
        manager._others = [pending.new]  # the list opens under both passphrases until the new salt is there
    listed = manager._files.listed()
    plain = {path for path, (data, _fresh) in staged.items() if not has_magic(data) and manager._files.name(path) not in listed}
    manager._files.expect({path: _digest_of(fresh) for path, (_data, fresh) in staged.items()})
    _replace_all(manager, staged, pending, plain)
    for folder in sorted({os.path.dirname(path) for path in files}):
        flush_folder(folder, strict=True)  # each new file is on the disk before the new salt is, or the salt is not written
    salt = os.path.join(keys_dir, "salt")
    _write_key_material(salt, pending.salt, like=salt)  # users who share the workspace go on reading it
    flush_folder(keys_dir, strict=True)  # and the new salt before ``salt.next`` goes
    manager._others = []
    manager._take_keys(passphrase, pending.salt, pending.new)
    _clean_up(manager)


def _clean_up(manager: EncryptionManager) -> None:
    """The new salt is on the disk: the list keeps the new bytes only, and what tells of the rotation goes."""
    manager._files.settle()  # from here under the new passphrase only
    for name in ("salt.previous", PENDING):  # the first one: a rotation of an earlier version that stopped
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(manager._keys_dir, name))
    flush_folder(manager._keys_dir)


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
    try:
        walk = walked(root)
        listed = manager._files.listed()
        missed = not_reached(manager, walk, listed)
    except Unreadable as exc:
        raise RuntimeError(f"key rotation refused: {exc}; nothing was written") from exc
    if missed:
        raise RuntimeError(
            "key rotation refused: these sealed files cannot be sealed again, and no passphrase would open them after it; nothing "
            f"was written: {names_of(missed)}"
        )
    for folder in walk.inner:
        _log.warning("key_rotation_left_a_folder_out", folder=os.path.relpath(folder, root), reason="its files have other keys")
    found, temps = walk.sealed, walk.temps
    if named is None:
        named = found
    if missing := sorted(set(found) - set(named)):
        raise RuntimeError(
            "key rotation refused: these sealed files are not among the files that it was given, and no passphrase would open "
            "them after it; nothing was written: " + ", ".join(os.path.relpath(path, root) for path in missing)
        )
    # A listed file in plain text: a write stopped while it was open, and it is sealed now. Any other one refuses at its look.
    named = _unique([*named, *(path for path in listed.values() if os.path.isfile(path))])
    _drop(temps)  # each one is a second copy of a file that is there
    return named, [path for path in named if not path.startswith(root + os.sep)]


def _pending_for(manager: EncryptionManager, new_passphrase: str) -> tuple[Pending, bool]:
    """The rotation to *new_passphrase*: the one that stopped part way, or a new one (``True``).

    Raises:
        RuntimeError: one to another passphrase stopped part way, and a file waits for its end.
    """
    from .encryption import _SALT_SIZE, _derive_pair

    there = pending_bytes_of(manager._keys_dir)
    if there is not None and there[:_SALT_SIZE] != manager._salt:
        if (pending := read_pending(there, new_passphrase)) is not None:
            manager._others = [pending.new]  # a file that the first run replaced opens with these
            return pending, False
        if not _opens_all(manager, outside_of(there)):
            raise RuntimeError(
                "key rotation refused: a rotation to another new passphrase stopped part way. Open the workspace with that "
                f"passphrase, or run the rotation to it again: both end it{outside_in_words(there)}"
            )
        put_aside(manager._keys_dir)
    salt = os.urandom(_SALT_SIZE)
    return Pending(salt, _derive_pair(new_passphrase, salt), manager._pair), True


def rotate(manager: EncryptionManager, new_passphrase: str, file_paths: list[str] | None) -> int:
    """Seal every sealed file of the workspace of *manager* with *new_passphrase*; returns the number of files sealed again.

    *file_paths* names them all, and can name plain files and files outside of the workspace, which are sealed too. With
    ``None`` they are the sealed files that are there.

    Raises:
        RuntimeError: refused, and nothing was changed.
        RotationStopped: it stopped part way. Open the workspace with the new passphrase: that ends it.
    """
    from .encryption import _write_key_material

    keys_dir = manager._keys_dir
    named = None if file_paths is None else _unique(file_paths)
    with exclusive(manager.workspace, [keys_dir]):
        pending, is_new = _pending_for(manager, new_passphrase)
        named, outside = _files_to_seal(manager, named)
        if is_new:
            pending = Pending(pending.salt, pending.new, pending.old, tuple(outside))
        else:
            named += [path for path in pending.outside if path not in named and _is_there(path)]
        staged = _stage_all(manager, named, pending)
        next_path = os.path.join(keys_dir, PENDING)
        try:
            if is_new:
                _write_key_material(next_path, bytes_of(pending), like=os.path.join(keys_dir, "salt"))
                flush_folder(keys_dir, strict=True)  # without it on the disk no file may get the new seal
            _finish(manager, new_passphrase, pending, staged, named)
        except BaseException as exc:
            _drop(fresh for _data, fresh in staged.values())
            if is_new and _all_old(staged, pending) and _salt_of(keys_dir) not in (pending.salt, None):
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


def _opens_all(manager: EncryptionManager, outside: Iterable[str]) -> bool:
    """True when the present passphrase alone opens every sealed file of the workspace and of *outside*: no file waits for
    ``salt.next``. A plain file waits for nothing. One of *outside* that is not there can be on another disk, so it waits."""
    from .encryption import _form_with, has_magic

    try:
        for path in outside:
            with open_bytes(path) as handle:
                if has_magic(data := handle.read()) and _form_with(manager._pair[0], data) is None:
                    return False
        for path in walked(manager.workspace).sealed:
            with open_bytes(path) as handle:
                if _form_with(manager._pair[0], handle.read()) is None:
                    return False
    except (OSError, Unreadable):
        return False
    return True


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


def _end_the_clean_up(manager: EncryptionManager, data: bytes) -> None:
    """At a start with the new passphrase: the rotation stopped between its new salt and the removal of ``salt.next``."""
    size = len(manager._salt)
    check = check_value(manager._pair)
    if is_mine(manager._keys_dir) or not hmac.compare_digest(data[size : size + len(check)], check):
        return
    try:
        with exclusive(manager.workspace, [manager._keys_dir], wait=START_WAIT):
            if pending_bytes_of(manager._keys_dir) == data and _salt_of(manager._keys_dir) == manager._salt:
                flush_folder(manager._keys_dir, strict=True)
                _clean_up(manager)
    except (OSError, RuntimeError) as exc:  # the next start tries again; every file opens
        _log.warning("stopped_key_rotation_not_ended", reason=f"{type(exc).__name__}: {exc}")


def _under_the_passphrase(paths: Iterable[str]) -> list[str]:
    """Those of *paths* that a passphrase seals. A record of the key service has another key, and a rotation leaves it."""
    from .encryption import _MAGIC_KMS

    out = []
    for path in paths:
        with open_bytes(path) as handle:
            if handle.read(len(_MAGIC_KMS)) != _MAGIC_KMS:
                out.append(path)
    return out


def end_a_stopped_one(manager: EncryptionManager, *, accept: bool = False) -> None:
    """At a start: take up the rotation that ``salt.next`` tells of, when the passphrase of *manager* is its new one.

    With *accept* only its keys are taken: the owner accepts the files as they are first, and the next start ends it.
    """
    from .encryption import _SALT_SIZE

    data = pending_bytes_of(manager._keys_dir)
    if data is None:
        return
    if data[:_SALT_SIZE] == manager._salt:
        return None if accept else _end_the_clean_up(manager, data)
    pending = read_pending(data, manager._passphrase)
    if pending is None:
        return  # this is the old passphrase
    manager._take_keys(manager._passphrase, manager._salt, pending.new)
    manager._others = [pending.old]
    if accept or is_mine(manager._keys_dir):
        return  # a restore put these keys in place and its files are still on their way: the next start ends the rotation
    try:
        with exclusive(manager.workspace, [manager._keys_dir], wait=START_WAIT):
            if pending_bytes_of(manager._keys_dir) != data:
                raise KeysBusy("another process ended the rotation or began one")
            files = [*_under_the_passphrase(_files_to_seal(manager, None)[0]), *pending.outside]
            staged = _stage_all(manager, files, pending)
            try:
                _finish(manager, manager._passphrase, pending, staged, files)
            finally:
                _drop(fresh for _data, fresh in staged.values())
        _log.info("stopped_key_rotation_ended", files=len(staged))
    except (OSError, RuntimeError) as exc:  # it reads and writes with both keys until a start can end it
        _log.warning("stopped_key_rotation_not_ended", reason=f"{type(exc).__name__}: {exc}")
        if (now := _salt_of(manager._keys_dir)) == pending.salt:
            manager._salt = now

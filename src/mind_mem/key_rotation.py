"""Passphrase rotation of a sealed workspace: the phases behind ``EncryptionManager.rotate_key``.

What rotates: each file that the caller names, each file of sealed lines
(:data:`mind_mem.sealed_graph_rows.SEALED_LINE_FILES`) and each journal of an apply
(:func:`mind_mem.sealed_values.value_files`), whose sealed fields are
re-sealed in place while every other byte stays equal. Before anything is
written, every regular file under the workspace root is checked: a sealed file
or a sealed line that is neither named by the caller nor a file of sealed lines
stops the rotation, with nothing written, because a rotation would leave it
under a key that no passphrase opens. A sealed copy outside the root is the
caller's to name.

The order on disk:

1. Stage every new payload in a ``.rotate.tmp`` file beside its original.
2. Keep the outgoing salt in ``salt.previous`` and write the incoming salt, with
   a check value of the new passphrase, to the pending key file ``salt.next``.
3. Swap each staged file in, in sorted path order.
4. Write the check value of the incoming key (``salt.check``), then ``salt``,
   then remove ``salt.next`` and ``salt.previous``.

A stop at any step leaves each file open under the old or the new passphrase:
the manager falls back to ``salt.previous`` and to ``salt.next``. Running the
rotation again with the same new passphrase finishes it: a file already under
the incoming key is kept as it is. Another new passphrase is refused, with
nothing written, while a pending salt that differs from ``salt`` exists. A
pending salt equal to ``salt`` is what a finished rotation left: it goes, and
the rotation starts new, so after that point the outgoing passphrase is the
new one.

The workspace's rotation lock (:func:`mind_mem.key_check.rotation_lock`) is
held from before the first read until the manager holds the new key. Each seal
of a corpus file takes it before it checks the key, so a seal by a manager made
before the rotation, in this process or another, waits for the rotation and is
then refused; a rotation that waits longer than the lock's timeout for a seal
to end is refused with nothing written. The files of sealed lines are locked
for the same span, so a line that the rotating manager
appends in that window is sealed under the key the rotation leaves. A manager
made before the rotation, in this process or another, still holds the outgoing
key: an append checks under the same lock that its salt is the salt on disk
and that its key gives the stored check value (:mod:`mind_mem.key_check`), and
refuses, so it seals no line under the outgoing key.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

from . import key_check
from .aside import ASIDE_DIR
from .encryption import (
    _SALT_SIZE,
    _derive_pair,
    _discard_previous_salt,
    _fsync_dir,
    _open_with,
    _pbkdf2,
    _seal_with,
    _write_key_material,
    has_magic,
)
from .file_share import open_bytes, replace_file
from .mind_filelock import FileLock, LockTimeout
from .observability import get_logger, metrics

if TYPE_CHECKING:
    from .encryption import EncryptionManager

_log = get_logger("encryption")

_PENDING = "salt.next"
_CHECK_LABEL = b"mind-mem pending rotation"
_TMP_SUFFIX = ".rotate.tmp"


def _check_value(keys: tuple[bytes, bytes]) -> bytes:
    return hmac.new(keys[0], _CHECK_LABEL, hashlib.sha256).digest()


def _read_pending(keys_dir: str) -> bytes | None:
    try:
        with open_bytes(os.path.join(keys_dir, _PENDING)) as fh:
            data = fh.read()
    except OSError:
        return None
    return data if len(data) == _SALT_SIZE + hashlib.sha256().digest_size else None


def _incoming(em: EncryptionManager, new_passphrase: str) -> tuple[bytes, tuple[bytes, bytes], bool, bool]:
    """(salt, keys, resumed, stale): the incoming salt and keys of this rotation.

    *resumed* is True when a pending rotation to *new_passphrase* is carried on;
    *stale* is True when a pending file must go before this rotation writes.
    """
    pending = _read_pending(em._keys_dir)
    if pending is not None and pending[:_SALT_SIZE] != em._salt:
        salt, check = pending[:_SALT_SIZE], pending[_SALT_SIZE:]
        keys = _derive_pair(new_passphrase, salt)
        if not hmac.compare_digest(check, _check_value(keys)):
            raise RuntimeError(
                "key rotation refused: a rotation to another new passphrase stopped part way; "
                "run the rotation again with the same new passphrase"
            )
        return salt, keys, True, False
    # No pending salt, or one equal to ``salt``: what a finished rotation left. It goes; this one starts new.
    salt = os.urandom(_SALT_SIZE)
    return salt, _derive_pair(new_passphrase, salt), False, pending is not None


def _older_release_stop(keys_dir: str) -> bool:
    """True when the key folder is as an older release leaves a rotation that stopped after a swap."""
    try:
        with open_bytes(os.path.join(keys_dir, "salt.previous")) as fh, open_bytes(os.path.join(keys_dir, "salt")) as cur:
            return fh.read() == cur.read() and not os.path.exists(os.path.join(keys_dir, _PENDING))
    except OSError:
        return False


def _unique(paths: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for path in paths:
        seen.setdefault(os.path.realpath(path), None)
    return list(seen)


def _stage_caller_files(
    em: EncryptionManager, paths: list[str], keys: tuple[bytes, bytes], read: dict[str, bytes] | None = None
) -> dict[str, bytes]:
    """The new payload of each caller file that is under the outgoing key; *read* gets the bytes that each was made from."""
    staged: dict[str, bytes] = {}
    for path in paths:
        try:
            with open_bytes(path) as fh:
                data = fh.read()
            if _open_with(keys, data) is not None:
                continue  # already under the incoming key: a resumed rotation
            plain = em.decrypt(data) if has_magic(data) else data
        except (OSError, ValueError) as exc:
            _log.error("key_rotation_decrypt_failed", path=path, error=str(exc))
            if _older_release_stop(em._keys_dir):
                raise RuntimeError(
                    f"key rotation aborted: {path!r} opens under no key. A rotation by an older release stopped part way here and "
                    "did not keep the new salt (salt.previous equals salt and there is no salt.next): restore the files that "
                    "do not open from a backup, then remove salt.previous"
                ) from exc
            raise RuntimeError(f"key rotation aborted: decrypt failed for {path!r}") from exc
        staged[path] = _seal_with(keys, plain)
        if read is not None:
            read[path] = data
    return staged


def _opener(em: EncryptionManager) -> Callable[[bytes], bytes | None]:
    """Opens sealed bytes under the outgoing key; None when it does not."""

    def open_old(sealed: bytes) -> bytes | None:
        try:
            return em.decrypt(sealed)
        except ValueError:
            return None

    return open_old


def _stage_line_files(em: EncryptionManager, files: list[str], keys: tuple[bytes, bytes]) -> tuple[dict[str, bytes], int]:
    """The new bytes of each file of sealed lines that holds a line under the outgoing key."""
    from .sealed_graph_rows import reseal_lines

    staged: dict[str, bytes] = {}
    total = 0
    for path in files:
        if not os.path.isfile(path):
            continue
        with open_bytes(path) as fh:
            data = fh.read()
        label = os.path.relpath(path, em.workspace)
        try:
            fresh, count = reseal_lines(data, label, _opener(em), lambda s: _open_with(keys, s), lambda p: _seal_with(keys, p))
        except RuntimeError as exc:
            raise RuntimeError(f"key rotation aborted: {exc}") from exc
        if count:
            staged[path] = fresh
            total += count
    return staged, total


def _stage_value_files(em: EncryptionManager, files: list[str], keys: tuple[bytes, bytes]) -> dict[str, bytes]:
    """The new bytes of each journal that holds a sealed value under the outgoing key."""
    from .sealed_values import reseal_values

    staged: dict[str, bytes] = {}
    for path in files:
        with open_bytes(path) as fh:
            data = fh.read()
        label = os.path.relpath(path, os.path.realpath(em.workspace))
        try:
            fresh, count = reseal_values(data, label, _opener(em), lambda s: _open_with(keys, s), lambda p: _seal_with(keys, p))
        except RuntimeError as exc:
            raise RuntimeError(f"key rotation aborted: {exc}") from exc
        if count:
            staged[path] = fresh
    return staged


def _unlisted_sealed_files(root: str, listed: set[str]) -> tuple[list[str], list[str]]:
    """Each file reached from *root* that holds sealed bytes and whose real path is not in *listed*, and each path that
    could not be read or listed. A folder that a forced restore moved aside has its own keys and is left out. A link is
    followed, once, and named with its target: its target is sealed data too."""
    from .sealed_graph_rows import sealed_entry
    from .sealed_values import holds_value

    found: list[str] = []
    unreadable: list[str] = []
    seen: set[str] = set()

    def failed(exc: OSError) -> None:
        unreadable.append(f"{os.path.relpath(str(exc.filename or root), root)} ({type(exc).__name__})")

    for dirpath, dirnames, filenames in os.walk(root, onerror=failed, followlinks=True):
        real_dir = os.path.realpath(dirpath)
        if real_dir in seen:
            dirnames[:] = []
            continue
        seen.add(real_dir)
        dirnames[:] = sorted(d for d in dirnames if d != ".mind-mem-keys" and not (d == ASIDE_DIR and dirpath == root))
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            real = os.path.realpath(path)
            if name.endswith(_TMP_SUFFIX) or real in listed or not os.path.isfile(real):
                continue
            try:
                with open_bytes(real) as fh:
                    data = fh.read()
            except OSError as exc:
                unreadable.append(f"{os.path.relpath(path, root)} ({type(exc).__name__})")
                continue
            if has_magic(data) or holds_value(data) or any(sealed_entry(raw) is not None for raw in data.splitlines()):
                named = os.path.relpath(path, root)
                found.append(named if real == os.path.abspath(path) else f"{named} (a link to {real})")
    return found, unreadable


def _write_staged(staged: dict[str, bytes]) -> dict[str, str]:
    """Write each staged payload beside its original; a failure removes every staged file and raises."""
    temps: dict[str, str] = {}
    try:
        for path, data in sorted(staged.items()):
            tmp = path + _TMP_SUFFIX
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)  # a stopped run's file, or a planted link: the link goes, never its target
            mode = os.stat(path).st_mode & 0o777
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0), mode)
            temps[path] = tmp
            with os.fdopen(fd, "wb") as fh:
                if hasattr(os, "fchmod"):
                    os.fchmod(fh.fileno(), mode)  # the mode of the file it replaces, whatever the umask
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
    except BaseException:
        for tmp in temps.values():
            with contextlib.suppress(FileNotFoundError):
                os.remove(tmp)
        raise
    return temps


def rotate(em: EncryptionManager, new_passphrase: str, file_paths: list[str]) -> int:
    """Re-seal the workspace of *em* under *new_passphrase*; return the count of caller files re-sealed."""
    from .sealed_graph_rows import SEALED_LINE_FILES
    from .sealed_values import value_files

    if new_passphrase != new_passphrase.strip():
        raise ValueError("key rotation refused: the new passphrase has blanks at its ends, which no store would use; nothing was written")
    keys_dir = em._keys_dir
    callers = _unique(file_paths)
    line_files = sorted(os.path.realpath(os.path.join(em.workspace, rel)) for rel in SEALED_LINE_FILES)
    if set(callers) & set(line_files):
        raise ValueError("key rotation refused: the sealed graph record is re-sealed line by line; leave it out of the file list")
    temps: dict[str, str] = {}
    swapped = 0
    created_pending = created_previous = False
    with contextlib.ExitStack() as held:
        try:  # the rotation lock first: a seal takes it before the file's lock, and the sealing pass before the record's
            held.enter_context(key_check.rotation_lock(keys_dir))
        except LockTimeout as exc:
            raise RuntimeError("key rotation refused: the workspace is being sealed; run the rotation again when that ends") from exc
        for path in line_files:
            if os.path.isdir(os.path.dirname(path)):
                held.enter_context(FileLock(path))
        values = value_files(em.workspace)
        if set(callers) & set(values):
            raise ValueError("key rotation refused: the journal of an apply is re-sealed value by value; leave it out of the file list")
        salt, keys, resumed, stale = _incoming(em, new_passphrase)
        clean = not resumed and not os.path.exists(os.path.join(keys_dir, "salt.previous"))
        if clean and (why := key_check.problem(em)) is not None:  # the old passphrase is the workspace's, unless resumed
            raise RuntimeError(f"key rotation refused: {why}")
        # Phase 1: open everything, then check the tree; nothing is written yet.
        sources: dict[str, bytes] = {}
        staged = _stage_caller_files(em, callers, keys, sources)
        callers_staged = len(staged)
        line_staged, lines = _stage_line_files(em, line_files, keys)
        staged.update(line_staged)
        staged.update(_stage_value_files(em, values, keys))
        unlisted, unreadable = _unlisted_sealed_files(em.workspace, set(callers) | set(line_files) | set(values))
        if unreadable:
            raise RuntimeError(
                "key rotation refused: these paths could not be checked for sealed data, which would be left under a key "
                "that no passphrase opens: " + ", ".join(unreadable)
            )
        if unlisted:
            raise RuntimeError(
                "key rotation refused: these files hold sealed data that the rotation was not given, "
                "and would be left under a key that no passphrase opens: " + ", ".join(unlisted)
            )
        try:
            for name in os.listdir(keys_dir):  # the temp key files of a run that stopped in a key write: each holds a salt
                if name.startswith(".salt-"):
                    os.remove(os.path.join(keys_dir, name))
            if stale:
                _discard_previous_salt(keys_dir, _PENDING)
            # Phase 2: stage, keep the outgoing salt, write the pending salt.
            temps = _write_staged(staged)
            if salt != em._salt:
                created_previous = not os.path.exists(os.path.join(keys_dir, "salt.previous"))
                _write_key_material(os.path.join(keys_dir, "salt.previous"), em._salt)
            if not resumed:
                _write_key_material(os.path.join(keys_dir, _PENDING), salt + _check_value(keys))
                created_pending = True
            # Phase 3: swap, in sorted path order. Under its lock a caller file must still hold the bytes that it was staged
            # from: a write that came after the staging (a plain file has no seal to wait on) is staged again, not lost.
            for path in sorted(temps):
                lock = FileLock(path) if path not in line_files else contextlib.nullcontext()
                with lock:
                    if path in sources:
                        with open_bytes(path) as fh:
                            now = fh.read()
                        if now != sources[path]:
                            _write_staged(_stage_caller_files(em, [path], keys))
                    replace_file(temps[path], path)
                swapped += 1
            for folder in sorted({os.path.dirname(path) for path in temps}):  # each swap is on the disk before the new salt
                _fsync_dir(folder)
            # Phase 4: the check value of the new key, the new salt, then the pending and the outgoing salt go.
            if salt != em._salt:
                with FileLock(os.path.join(keys_dir, "salt")):  # the check value and the salt under the salt's lock
                    _write_key_material(os.path.join(keys_dir, key_check.CHECK_NAME), key_check.value(salt, keys[0]))
                    _write_key_material(os.path.join(keys_dir, "salt"), salt)
            _discard_previous_salt(keys_dir, _PENDING)
            _discard_previous_salt(keys_dir)
        except Exception as exc:
            for path, tmp in temps.items():
                with contextlib.suppress(OSError):
                    if os.path.exists(tmp):
                        os.remove(tmp)
            if swapped == 0 and created_pending:
                with contextlib.suppress(OSError):  # the error that stopped the run is the one raised
                    _discard_previous_salt(keys_dir, _PENDING)
                    if created_previous:
                        _discard_previous_salt(keys_dir)
                raise
            if swapped or resumed:
                raise RuntimeError("key rotation stopped part way: run the rotation again with the same new passphrase") from exc
            raise
        # The manager holds the new key before the files of sealed lines unlock.
        em._salt, em._passphrase = salt, new_passphrase
        em._key = _pbkdf2(new_passphrase, salt)
        em._mac_key, em._enc_key = keys
    _log.info("key_rotation_complete", files=callers_staged, line_files=len(line_staged), sealed_lines=lines, resumed=resumed)
    metrics.inc("key_rotations")
    return callers_staged


__all__: list[str] = ["rotate"]

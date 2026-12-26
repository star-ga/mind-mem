# Copyright 2026 STARGA, Inc.
"""Is anything in a workspace sealed? Asked only when the salt file is absent, or the data key of the key service.

The salt is half the key material and nothing else holds it. When the salt
file is gone but the workspace still holds content sealed under it, a fresh
salt gives another key: every sealed block becomes unreadable and each read
reports tampering. So before a salt is made, :func:`find_sealed` looks for
any kind of sealed content the store writes, and the start refuses on the
first one found (:class:`SaltMissing`), changing nothing.

The kinds it looks for:

- a second salt in the key folder: ``salt.previous`` or ``salt.next`` (a rotation
  in flight or cut short);
- a mark that an undo window left a sealed file in plaintext
  (``.mind-mem-wal/unsealed``);
- any file in the workspace whose first bytes are a ciphertext header, in
  either record format: corpus files, their snapshots and WAL copies, KMS
  records and ``encrypt_file`` output anywhere inside the workspace.

A record of the KMS form needs the data key and not the salt. So when the
wrapped data key is in the key folder, such a record, or that key alone, is no
reason to refuse.

It does not go below a folder that has keys of its own: that is another
workspace, and its files open with those keys. ``lost+found`` in the root is the
file system's own folder, which only root can read, and is passed over.

The walk does not follow links (a link names content elsewhere), opens only
regular files at least as long as the smallest sealed record, read-only and
through :func:`_read_header` alone, reads the 6 bytes of each header and no
more, and stops at the first find. A workspace folder that does not exist holds
nothing sealed. A file or folder it cannot read is not proof of anything, so the
start refuses there too, names it and says why
(:class:`WorkspaceUnreadable`). It is bounded
by :data:`WALK_LIMIT` entries: a larger workspace is not proved clean, so the
start refuses and says why. When the salt file is present, none of this runs.

In the key service form the files are sealed with a data key that lies wrapped in
the key folder. When only that file is gone, the same walk looks for a record of
that form (:func:`refuse_if_data_key_lost`) before a new data key is made.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from .aside import ASIDE_DIR
from .sealed_set import KEYS_DIR

#: The most directory entries the walk looks at before it gives up proving the workspace clean.
WALK_LIMIT = 1_000_000

#: The files that make a key folder one that opens something, beside the salt: two other salts and the wrapped data key.
_KEY_RECORDS = (_PREVIOUS, _NEXT, _DATA_KEY) = ("salt.previous", "salt.next", "tenant-default.dek")
#: The folders of the root that hold nothing sealed under this workspace's keys: a forced restore puts files with their own
#: keys into the first one, and the file system makes the second one. The key records are looked at by their
#: names, and the last one holds a list.
_PASSED_OVER = (ASIDE_DIR, "lost+found", KEYS_DIR, ".mind-mem-sealed")

__all__ = [
    "WALK_LIMIT",
    "DataKeyMissing",
    "SaltMissing",
    "WorkspaceUnreadable",
    "find_sealed",
    "has_own_keys",
    "refuse_if_data_key_lost",
    "refuse_if_sealed",
]


class SaltMissing(ValueError):
    """The salt file is absent and the workspace holds content sealed under it."""

    cause = "salt_missing"


class DataKeyMissing(ValueError):
    """The wrapped data key of the key service is absent and the workspace holds content sealed with it."""

    cause = "data_key_missing"


class WorkspaceUnreadable(ValueError):
    """The salt file is absent, and a file or folder of the workspace cannot be read, so nobody knows what it holds."""

    cause = "workspace_unreadable"


def _smallest_record() -> int:
    from .encryption import _KMS_RECORD_OVERHEAD, _MAC_SIZE, _MAGIC, _NONCE_SIZE

    return min(_KMS_RECORD_OVERHEAD, len(_MAGIC) + _NONCE_SIZE + _MAC_SIZE)


#: The one read of the walk; a test counts the bytes here, at the read.
_read = os.read


def _read_header(path: str, size: int) -> bytes:
    """The first *size* bytes of *path*, opened read-only without following a link."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    try:
        return _read(fd, size)
    finally:
        os.close(fd)


def _unreadable(path: str, exc: OSError) -> WorkspaceUnreadable:
    return WorkspaceUnreadable(
        f"{path!r} cannot be read ({type(exc).__name__}: {exc.strerror or 'no reason given'}), so the start cannot tell "
        "whether the workspace holds sealed files. Nothing was made: let this user read it, then start again"
    )


def has_own_keys(folder: str) -> bool:
    """True when *folder* is a workspace of its own: its key folder holds a key."""
    return any(os.path.isfile(os.path.join(folder, KEYS_DIR, name)) for name in ("salt", *_KEY_RECORDS))


def _has_own_keys(folder: str, entries: list[os.DirEntry[str]]) -> bool:
    """True when *folder* is a workspace inside this one: it has a key folder that holds a key."""
    return any(entry.name == KEYS_DIR for entry in entries) and has_own_keys(folder)


def find_sealed(workspace: str, keys_dir: str, *, limit: int = WALK_LIMIT) -> str | None:
    """The first sealed file or key record found in *workspace*, or ``None``.

    Raises:
        SaltMissing: when the walk passes *limit* entries without a find.
        WorkspaceUnreadable: when it meets a file or folder it cannot read.
    """
    from .encryption import _MAGIC_KMS, has_magic

    for name in (_PREVIOUS, _NEXT):
        if os.path.lexists(os.path.join(keys_dir, name)):
            return os.path.join(keys_dir, name)
    data_key = os.path.lexists(os.path.join(keys_dir, _DATA_KEY))
    marks = os.path.join(workspace, ".mind-mem-wal", "unsealed")
    try:
        if not data_key and os.path.isdir(marks) and any(True for _ in os.scandir(marks)):
            return marks
    except OSError as exc:
        raise _unreadable(marks, exc) from exc
    return _walk(
        workspace,
        lambda header: has_magic(header) and not (data_key and header == _MAGIC_KMS),
        limit,
        SaltMissing(
            f"the salt file in {keys_dir!r} is missing and the workspace has more than {limit} entries, "
            "too many to prove that nothing in it is sealed: restore the salt file from a backup or, if nothing "
            "was ever encrypted here, move the other files out of the workspace"
        ),
    )


def _walk(workspace: str, sealed: Callable[[bytes], bool], limit: int, too_many: ValueError) -> str | None:
    """The first file of *workspace* whose header is *sealed*, or ``None``; raise *too_many* past *limit* entries."""
    from .encryption import _MAGIC

    smallest, seen, pending = _smallest_record(), 0, [workspace]
    while pending:
        folder = pending.pop()
        try:
            entries = list(os.scandir(folder))
        except FileNotFoundError:
            continue  # no workspace there yet, or a folder that is gone since the listing: nothing in it to be sealed
        except OSError as exc:
            raise _unreadable(folder, exc) from exc
        if folder != workspace and _has_own_keys(folder, entries):
            continue
        for entry in entries:
            if folder == workspace and entry.name in _PASSED_OVER:
                continue
            seen += 1
            if seen > limit:
                raise too_many
            try:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                    continue
                if not entry.is_file(follow_symlinks=False) or entry.stat(follow_symlinks=False).st_size < smallest:
                    continue
                if sealed(_read_header(entry.path, len(_MAGIC))):
                    return entry.path
            except FileNotFoundError:
                continue  # gone between the listing and the read: nothing there to be sealed
            except OSError as exc:
                raise _unreadable(entry.path, exc) from exc
    return None


def refuse_if_sealed(workspace: str, keys_dir: str, salt_path: str) -> None:
    """Refuse to make a salt (raise :class:`SaltMissing`) when sealed content is found; change nothing."""
    found = find_sealed(workspace, keys_dir)
    if found is not None:
        raise SaltMissing(
            f"the salt file {salt_path!r} is missing and the workspace holds sealed content ({found!r}): "
            "a new salt would make every sealed file unreadable. Restore it from a backup: mind-mem-backup restore puts it back."
        )


def refuse_if_data_key_lost(workspace: str, path: str, *, limit: int = WALK_LIMIT) -> None:
    """Refuse to make a data key at *path* (raise :class:`DataKeyMissing`) when a file was sealed with one; change nothing."""
    from .encryption import _MAGIC_KMS

    restore = "Restore it from a backup: mind-mem-backup restore puts it back."
    found = _walk(
        workspace,
        lambda header: header == _MAGIC_KMS,
        limit,
        DataKeyMissing(f"the data key {path!r} is missing and the workspace has more than {limit} entries, too many to look at. {restore}"),
    )
    if found is not None and not os.path.lexists(path):  # a second first start may have made it, and sealed, since
        raise DataKeyMissing(
            f"the data key {path!r} is missing and the workspace holds a file that was sealed with it ({found!r}): "
            f"a new one would make every such file unreadable. {restore}"
        )

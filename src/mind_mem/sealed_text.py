# Copyright 2026 STARGA, Inc.
"""Read and change a text file of the workspace that may be sealed, under the lock its caller holds.

The proposal files are written as text: a staged block is appended, a status
line is rewritten. On a sealed file (one that opens with a ciphertext magic) an
append in text mode puts plain bytes after the sealed ones, and the file no
longer decrypts: every proposal in it is lost. Here a sealed file is read with
the key of its workspace's store, changed in memory and written back whole,
sealed, through a temp file and a replace in its folder. A plain file is read
and appended exactly as before. A sealed file with no usable key refuses with
the cause, and the file is left as it is.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any

from .private_files import owner_only
from .sealed_writes import refuse_beside_sealed

__all__ = ["append_text", "blocks_reader", "open_sealed", "removed", "rewrite_text", "sealed_key", "text_of", "write_text"]


def sealed_key(path: str) -> Any:
    """The key that opens *path*, or ``None`` when *path* is missing or plain.

    The key is the one of the store of the workspace that holds *path*.

    Raises:
        StoreRefused: *path* is sealed and that store has no key (no passphrase), or it cannot start; or *path* is plain and
            the list of the sealed files names it.
    """
    from .encryption import _MAGIC, has_magic
    from .file_share import open_bytes
    from .sealed_list import names_plain

    try:
        with open_bytes(path) as handle:
            head = handle.read(len(_MAGIC))
    except FileNotFoundError:
        head = b""
    if not has_magic(head):
        if (workspace := names_plain(path)) is not None:
            with contextlib.suppress(FileNotFoundError):  # gone with its list since the look: a restore moved both aside
                _key_of(path, workspace).decrypt_file(path)  # refuses: a plain text stands in the place of a sealed file, or nothing does
        return None
    return _key_of(path)


def _key_of(path: str, workspace: str | None = None) -> Any:
    """The key of *workspace*, else of the one that holds the sealed file *path*. Refuses as :func:`sealed_key` says."""
    from .block_store_encrypted import EncryptedBlockStore
    from .storage import corpus_store
    from .storage.refusal import StoreRefused

    root = workspace or _root_of(path)
    store = corpus_store(root)
    if not isinstance(store, EncryptedBlockStore):
        raise StoreRefused(
            f"{os.path.basename(path)!r} is sealed and the store of its workspace has no key: set MIND_MEM_ENCRYPTION_PASSPHRASE",
            cause="passphrase_missing",
            workspace=root,
        )
    return store._em


def _root_of(path: str) -> str:
    """The workspace whose keys seal *path*: the nearest folder above it with a salt, else the workspace that holds it.

    A snapshot folder holds corpus folders of its own, so it looks like a workspace, but its files carry the seal of the
    workspace around it. No key folder is made to look.
    """
    from .sealed_set import KEYS_DIR
    from .storage.corpus_files import store_root

    where = folder = os.path.dirname(os.path.abspath(path))
    while not os.path.isfile(os.path.join(folder, KEYS_DIR, "salt")):
        if os.path.dirname(folder) == folder:
            return store_root(where) or where
        folder = os.path.dirname(folder)
    return folder


def open_sealed(path: str, key: Any, *, universal: bool = False) -> str:
    """The text of the sealed file *path*, opened with *key* (from :func:`sealed_key`).

    With *universal* its line ends read as a plain file's do in text mode (``\r\n`` and ``\r`` as ``\n``).
    """
    from .path_redact import public_cause
    from .storage.refusal import StoreRefused

    name, where = os.path.basename(path), os.path.dirname(os.path.abspath(path))
    try:
        data = bytes(key.decrypt_file(path))
    except (OSError, ValueError) as exc:  # a wrong or rotated key fails the MAC check
        raise StoreRefused(
            f"cannot decrypt {name!r}: {public_cause(exc)}. The workspace passphrase may be wrong or rotated.",
            cause="decrypt_failed",
            workspace=where,
        ) from exc
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise StoreRefused(
            f"{name!r} decrypts, but what it holds is not UTF-8 text: the file is damaged, not the passphrase.",
            cause="decrypt_failed",
            workspace=where,
        ) from exc
    return text.replace("\r\n", "\n").replace("\r", "\n") if universal else text


def text_of(path: str) -> str:
    """The text of *path*: a sealed file opened with its key, a plain file read as UTF-8 as before."""
    from .file_share import read_text

    key = sealed_key(path)
    return read_text(path) if key is None else open_sealed(path, key, universal=True)


def blocks_reader(read: Any) -> Any:
    """A per-file reader for a read-after-write: *read* (the seam's reader of a started store) for a plain file,
    and for a sealed file its blocks opened with its key. It holds no store and no key between calls.
    """
    from .block_parser import parse_blocks

    def read_back(path: str) -> list[dict[str, Any]]:
        key = sealed_key(path)
        if key is None:
            return list(read(path))
        return parse_blocks(open_sealed(path, key, universal=True))

    return read_back


def rewrite_text(path: str, text: str, key: Any) -> None:
    """Write *text* over *path*, sealed with *key*: checked in memory before the replace, and read back after it.

    Raises:
        StoreRefused: a restore or a rotation changes the keys now, or did after *key* was made; nothing is written.
    """
    from .file_share import open_bytes
    from .key_guard import check

    check(key)  # the caller holds the lock of the file: no restore and no rotation changes the keys before the replace
    data = key.record_for(path, text.encode("utf-8"))
    if bytes(key.decrypt(data)) != text.encode("utf-8"):  # before the replace: a failed check leaves the file as it is
        raise ValueError(f"the sealed bytes for {os.path.basename(path)!r} do not open to the text: nothing was written")
    try:
        with open_bytes(path) as handle:
            now = handle.read()
    except FileNotFoundError:
        now = b""
    key.put(path, data, now)
    with open_bytes(path) as handle:
        there = handle.read()
    if there != data:
        raise ValueError(f"the sealed write of {os.path.basename(path)!r} did not read back as written")


def append_text(path: str, text: str, *, seal_with: Any = None, fsync: bool = False) -> None:
    """Append *text* to *path*: in text mode to a plain or missing file, as before; to a sealed file, whole and sealed.

    *seal_with* is the key of the source when *text* came from a sealed file: the target is then sealed too, a missing
    or plain one in the same write (its old text and *text*), so sealed text never lands plain on disk.
    *fsync* is for a caller that removes the source next: a plain append is on the disk before the call returns.
    """
    key = sealed_key(path)
    if key is None and seal_with is None:
        refuse_beside_sealed(path)
        with open(path, "a", encoding="utf-8", opener=owner_only) as handle:
            handle.write(text)
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        return
    if key is None:
        try:
            with open(path, encoding="utf-8", newline="") as handle:
                old = handle.read()
        except FileNotFoundError:
            old = ""
        rewrite_text(path, old + text, seal_with)
        return
    rewrite_text(path, open_sealed(path, key) + text, key)


def write_text(path: str, text: str) -> None:
    """Write *text* over *path* as the file is now: sealed when it is sealed, else in text mode, as before."""
    from .mind_filelock import FileLock

    if sealed_key(path) is None:
        refuse_beside_sealed(path)
        with open(path, "w", encoding="utf-8", opener=owner_only) as handle:
            handle.write(text)
        return
    with FileLock(path):
        rewrite_text(path, text, _key_of(path))


def removed(path: str, key: Any) -> None:
    """The caller removed the file *path*, which was sealed with *key* (``None``: it was plain): the list drops its name."""
    if key is not None:
        key._files.forget(path)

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

The order of the locks is the one of :mod:`mind_mem.key_check`: the rotation
lock of the workspace first, then the file's lock (:func:`write_lock`). A
sealed write that runs without the rotation lock refuses, and so does a key
that is not the workspace's key now; nothing is written.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from typing import Any

__all__ = ["append_text", "blocks_reader", "key_root", "open_sealed", "rewrite_text", "sealed_key", "text_of", "write_lock"]


@contextlib.contextmanager
def write_lock(path: str, **lock: Any) -> Iterator[None]:
    """The rotation lock of the workspace of *path* when it has keys, then ``FileLock(path, **lock)``: the one order.

    A writer of a file that may be sealed takes this in place of the file's own lock, so a rotation never waits on
    the writer while the writer waits on the rotation.
    """
    from . import key_check
    from .mind_filelock import FileLock

    root = key_root(path)
    keys = os.path.join(root, ".mind-mem-keys") if root is not None else ""
    refusal = "a passphrase rotation of this workspace is still running: try again later; nothing was written"
    with key_check.rotation_lock(keys, refusal) if keys and os.path.isdir(keys) else contextlib.nullcontext(), FileLock(path, **lock):
        yield


def _keyed_or_configured(folder: str) -> bool:
    """A folder is a workspace here only by its ``mind-mem.json`` or its key folder, never by the names of its folders."""
    return os.path.isfile(os.path.join(folder, "mind-mem.json")) or os.path.isdir(os.path.join(folder, ".mind-mem-keys"))


def key_root(path: str) -> str | None:
    """The workspace whose keys seal *path*: the one place that decides where the key folder of a file is.

    1. A workspace with its own ``mind-mem.json`` and its own key folder: it is the workspace.
    2. Its own ``mind-mem.json``, no key folder, and nothing above it with ``mind-mem.json`` or a key folder: the same.
    3. Its own ``mind-mem.json``, no key folder, inside a corpus folder of a workspace above it, and a key in question
       (a sealed file, or a store that seals): refused, and the text names both folders.
    4. As 3 with no key in question: a plain write, as before.
    With no ``mind-mem.json`` of its own or above, the keys decide (:func:`_by_the_keys`).
    """
    from .corpus_registry import CORPUS_DIRS
    from .storage.corpus_files import store_root
    from .storage.refusal import StoreRefused

    where = os.path.dirname(os.path.abspath(path))
    root = store_root(where)
    folder = os.path.realpath(root or where)
    configured = os.path.isfile(os.path.join(folder, "mind-mem.json"))
    keys = os.path.isdir(os.path.join(folder, ".mind-mem-keys"))
    child, up = folder, os.path.dirname(folder)
    above, config_above, inside, outer = False, False, "", ""
    while up != child:
        above = above or _keyed_or_configured(up)
        config_above = config_above or os.path.isfile(os.path.join(up, "mind-mem.json"))
        if not inside and os.path.basename(child) in CORPUS_DIRS and _keyed_or_configured(up):
            inside, outer = os.path.basename(child), up
        child, up = up, os.path.dirname(up)
    if configured:
        if keys or not inside:
            return root  # rules 1 and 2: the file is not opened for them
        if not (_sealed(path) or os.environ.get("MIND_MEM_ENCRYPTION_PASSPHRASE", "").strip()):
            return root  # rule 4: a plain write, no key is in question
        why = (
            f"{os.path.basename(folder)!r} is a workspace and also the {inside!r} folder of the corpus of the workspace "
            f"{os.path.basename(outer)!r} above it"
        )
    elif config_above:
        return root
    else:
        return _by_the_keys(path, where, root)
    raise StoreRefused(
        f"the keys of {os.path.basename(path)!r} are not known: {why}; nothing was written", cause="start_failed", workspace=where
    )


def _by_the_keys(path: str, where: str, root: str | None) -> str | None:
    """No ``mind-mem.json`` of its own or above: the key folders above *path*, the nearest first, decide.

    A sealed file goes to the first folder whose key opens it (the MAC decides, not the place); with one key folder
    nothing is opened to decide. A new or plain file goes to the one key folder above it. Each folder tried is one key
    derivation, only when there is more than one.

    Raises:
        StoreRefused: no key folder above a sealed file opens it, or a new file has more than one key folder above it.
    """
    from .storage.refusal import StoreRefused

    holders, here = [], os.path.realpath(where)
    while True:
        if os.path.isfile(os.path.join(here, ".mind-mem-keys", "salt")):  # a holder has a salt; an empty folder has no key
            holders.append(here)
        if os.path.dirname(here) == here:
            break
        here = os.path.dirname(here)
    name = os.path.basename(path)
    passphrase = os.environ.get("MIND_MEM_ENCRYPTION_PASSPHRASE", "").strip()
    if _sealed(path):
        if len(holders) == 1 or (holders and not passphrase):  # one key, or no passphrase: the start answers for it
            return holders[0]
        from .file_share import open_bytes
        from .salt_place import SaltUnusable, try_key

        with open_bytes(path) as handle:
            data = handle.read()
        unusable = []
        for holder in holders:
            try:
                manager = try_key(holder, passphrase)  # writes nothing in the folder it tries
            except SaltUnusable as exc:
                unusable.append(str(exc))
                continue
            try:
                manager.decrypt(data)  # type: ignore[attr-defined]
            except ValueError:  # the MAC of another key: not this folder
                continue
            return holder
        why = "; ".join([f"no key folder above it opens the file ({len(holders)} tried)", *unusable])
    elif len(holders) <= 1:
        return holders[0] if holders else root
    else:
        named = ", ".join(os.path.basename(h) for h in holders)
        why = f"more than one key folder is above it ({named}): add a mind-mem.json to the workspace"
    raise StoreRefused(f"the keys of {name!r} are not known: {why}; nothing was written", cause="start_failed", workspace=where)


def sealed_key(path: str) -> Any:
    """The key that opens *path*, or ``None`` when *path* is missing or plain.

    The key is the one of the store of the workspace that holds *path*.

    Raises:
        StoreRefused: *path* is sealed and that store has no key (no passphrase), or it cannot start.
    """
    from .encryption import _MAGIC, has_magic
    from .file_share import open_bytes

    try:
        with open_bytes(path) as handle:
            head = handle.read(len(_MAGIC))
    except FileNotFoundError:
        return None
    if not has_magic(head):
        return None
    from .block_store_encrypted import EncryptedBlockStore
    from .storage import corpus_store
    from .storage.refusal import StoreRefused

    root = key_root(path) or os.path.dirname(os.path.abspath(path))
    store = corpus_store(root)
    if not isinstance(store, EncryptedBlockStore):
        raise StoreRefused(
            f"{os.path.basename(path)!r} is sealed and the store of its workspace has no key: set MIND_MEM_ENCRYPTION_PASSPHRASE",
            cause="passphrase_missing",
            workspace=root,
        )
    return store._em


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
    key = sealed_key(path)
    if key is None:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    return open_sealed(path, key, universal=True)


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

    The caller holds the rotation lock (:func:`write_lock`); *key* must be the workspace's key now. Either refusal
    is raised before the first byte is written.
    """
    from . import key_check
    from .encryption import _replace_corpus_file

    if not key_check.holds(key):
        raise key_check.WorkspaceKeyError(
            f"a sealed write of {os.path.basename(path)!r} must hold the rotation lock before the file's lock; nothing was written"
        )
    key_check.refuse(key)
    data = key.encrypt(text.encode("utf-8"))
    if bytes(key.decrypt(data)) != text.encode("utf-8"):  # before the replace: a failed check leaves the file as it is
        raise ValueError(f"the sealed bytes for {os.path.basename(path)!r} do not open to the text: nothing was written")
    _replace_corpus_file(path, data)
    if open_sealed(path, key) != text:
        raise ValueError(f"the sealed write of {os.path.basename(path)!r} did not read back as written")


def append_text(path: str, text: str, *, seal_with: Any = None) -> None:
    """Append *text* to *path*: in text mode to a plain or missing file, as before; to a sealed file, whole and sealed.

    *seal_with* is the key of the source when *text* came from a sealed file: the target is then sealed too, a missing
    or plain one in the same write (its old text and *text*), so sealed text never lands plain on disk.
    """
    key = seal_with if seal_with is not None else sealed_key(path)
    if key is None and seal_with is None:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)
        return
    if not _sealed(path):
        try:
            with open(path, encoding="utf-8", newline="") as handle:
                old = handle.read()
        except FileNotFoundError:
            old = ""
        rewrite_text(path, old + text, seal_with)
        return
    rewrite_text(path, open_sealed(path, key) + text, key)


def _sealed(path: str) -> bool | None:
    """True when *path* opens with the ciphertext magic, False when it is plain, None when it is missing."""
    from .encryption import _MAGIC, has_magic
    from .file_share import open_bytes

    try:
        with open_bytes(path) as handle:
            return has_magic(handle.read(len(_MAGIC)))
    except FileNotFoundError:
        return None

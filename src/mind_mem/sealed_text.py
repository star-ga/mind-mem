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

import os
from typing import Any

__all__ = ["append_text", "blocks_reader", "open_sealed", "rewrite_text", "sealed_key", "text_of"]


def sealed_key(path: str) -> Any:
    """The key that opens *path*, or ``None`` when *path* is missing or plain.

    The key is the one of the store of the workspace that holds *path*.

    Raises:
        StoreRefused: *path* is sealed and that store has no key (no passphrase), or it cannot start.
    """
    from .encryption import _MAGIC, has_magic

    try:
        with open(path, "rb") as handle:
            head = handle.read(len(_MAGIC))
    except FileNotFoundError:
        return None
    if not has_magic(head):
        return None
    from .block_store_encrypted import EncryptedBlockStore
    from .storage import corpus_store
    from .storage.corpus_files import store_root
    from .storage.refusal import StoreRefused

    root = store_root(os.path.dirname(os.path.abspath(path))) or os.path.dirname(os.path.abspath(path))
    store = corpus_store(root)
    if not isinstance(store, EncryptedBlockStore):
        raise StoreRefused(
            f"{os.path.basename(path)!r} is sealed and the store of its workspace has no key: set MIND_MEM_ENCRYPTION_PASSPHRASE",
            cause="passphrase_missing",
            workspace=root,
        )
    return store._em


def open_sealed(path: str, key: Any) -> str:
    """The text of the sealed file *path*, opened with *key* (from :func:`sealed_key`)."""
    from .storage.refusal import StoreRefused

    try:
        return bytes(key.decrypt_file(path)).decode("utf-8")
    except (OSError, ValueError) as exc:  # a wrong or rotated key fails the MAC check
        raise StoreRefused(
            f"cannot decrypt {os.path.basename(path)!r}: {exc}. The workspace passphrase may be wrong or rotated.",
            cause="decrypt_failed",
            workspace=os.path.dirname(os.path.abspath(path)),
        ) from exc


def text_of(path: str) -> str:
    """The text of *path*: a sealed file opened with its key, a plain file read as UTF-8 as before."""
    key = sealed_key(path)
    if key is None:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    return open_sealed(path, key)


def blocks_reader(read: Any) -> Any:
    """A per-file reader for a read-after-write: *read* (the seam's reader of a started store) for a plain file,
    and for a sealed file its blocks opened with its key. It holds no store and no key between calls.
    """
    from .block_parser import parse_blocks

    def read_back(path: str) -> list[dict[str, Any]]:
        key = sealed_key(path)
        if key is None:
            return list(read(path))
        return parse_blocks(open_sealed(path, key).replace("\r\n", "\n").replace("\r", "\n"))

    return read_back


def rewrite_text(path: str, text: str, key: Any) -> None:
    """Write *text* over the sealed file *path*, sealed with *key*, and check that it opens to *text*."""
    from .encryption import _replace_corpus_file

    _replace_corpus_file(path, key.encrypt(text.encode("utf-8")))
    if open_sealed(path, key) != text:
        raise ValueError(f"the sealed write of {os.path.basename(path)!r} did not read back as written")


def append_text(path: str, text: str) -> None:
    """Append *text* to *path*: in text mode to a plain or missing file, as before; to a sealed file, whole and sealed."""
    key = sealed_key(path)
    if key is None:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)
        return
    rewrite_text(path, open_sealed(path, key) + text, key)

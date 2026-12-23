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

__all__ = [
    "append_text",
    "blocks_reader",
    "open_sealed",
    "rewrite_text",
    "seal_of",
    "sealed_by",
    "sealed_key",
    "tail_by",
    "text_by",
    "text_of",
    "write_text",
]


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


def sealed_by(read: Any, path: str) -> Any:
    """The key of the store that *read* came from when *path* is sealed, else ``None``: no second store starts.

    *read* is the reader of a started store (see :func:`mind_mem.storage.corpus_files.reader_of`) that has just read
    *path*: on a sealed file only the encrypted store's reader gives blocks, so its key is there.
    """
    from .encryption import _MAGIC, has_magic

    with open(path, "rb") as handle:
        if not has_magic(handle.read(len(_MAGIC))):
            return None
    return getattr(getattr(read, "__self__", None), "_em", None)


def open_sealed(path: str, key: Any, *, universal: bool = False) -> str:
    """The text of the sealed file *path*, opened with *key* (from :func:`sealed_key`).

    With *universal* its line ends read as a plain file's do in text mode (``\r\n`` and ``\r`` as ``\n``).
    """
    text = _decoded(path, _opened(path, key))
    return text.replace("\r\n", "\n").replace("\r", "\n") if universal else text


def _opened(path: str, key: Any, sealed: bytes | None = None) -> bytes:
    """The bytes that the sealed file *path* holds, opened with *key*; *sealed* are its bytes when they are read already."""
    from .path_redact import public_cause
    from .storage.refusal import StoreRefused

    try:
        return bytes(key.decrypt_file(path) if sealed is None else key.decrypt(sealed))
    except (OSError, ValueError) as exc:  # a wrong or rotated key fails the MAC check
        raise StoreRefused(
            f"cannot decrypt {os.path.basename(path)!r}: {public_cause(exc)}. The workspace passphrase may be wrong or rotated.",
            cause="decrypt_failed",
            workspace=os.path.dirname(os.path.abspath(path)),
        ) from exc


def _decoded(path: str, data: bytes, errors: str = "strict") -> str:
    """The text of *data*, which the sealed file *path* held. Raises ``StoreRefused`` when it is not UTF-8 (a damaged file)."""
    from .storage.refusal import StoreRefused

    try:
        return data.decode("utf-8", errors=errors)
    except UnicodeDecodeError as exc:
        raise StoreRefused(
            f"{os.path.basename(path)!r} decrypts, but what it holds is not UTF-8 text: the file is damaged, not the passphrase.",
            cause="decrypt_failed",
            workspace=os.path.dirname(os.path.abspath(path)),
        ) from exc


def _read_by(read: Any, path: str) -> tuple[bytes, bool]:
    """The bytes that *path* holds and whether it is sealed, from one open: a sealed file is opened with the key of the
    store that *read* came from (see :func:`mind_mem.storage.corpus_files.reader_of`), and refuses when that has none.
    """
    from .encryption import has_magic
    from .file_share import open_bytes

    with open_bytes(path) as handle:
        data = handle.read()
    if not has_magic(data):
        return data, False
    key = getattr(getattr(read, "__self__", None), "_em", None)
    if key is None:
        from .storage.refusal import refuse_sealed

        refuse_sealed(path)
    return _opened(path, key, data), True


def text_by(read: Any, path: str, *, errors: str = "strict") -> str:
    """The text of *path* as a text-mode read gives it (UTF-8, line ends as ``\\n``), plain or sealed, from one open.

    *read* is the seam's reader of a started store: no store starts here. A plain file raises what ``open`` and a read
    raise on it.

    Raises:
        StoreRefused: *path* is sealed and the store of *read* has no key, or its key does not open it.
    """
    data, sealed = _read_by(read, path)
    text = _decoded(path, data, errors) if sealed else data.decode("utf-8", errors=errors)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def tail_by(read: Any, path: str, limit: int) -> tuple[str, bool]:
    """The last *limit* bytes of what *path* holds, as text (a broken byte becomes U+FFFD), and whether bytes came before
    them. A plain file is read from there on; a sealed file is opened whole, with the key of the store of *read*.
    """
    from .encryption import _MAGIC, has_magic
    from .file_share import open_bytes

    with open_bytes(path) as handle:
        if not has_magic(handle.read(len(_MAGIC))):
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - limit))
            return handle.read().decode("utf-8", errors="replace"), size > limit
    data = _read_by(read, path)[0]
    return data[-limit:].decode("utf-8", errors="replace"), len(data) > limit


def seal_of(read: Any, *paths: str) -> Any:
    """The key for a file that is made from the text of *paths*: the store key of *read* when one of them is sealed, else
    ``None``. A missing path has no say. With it, :func:`write_text` keeps the text of a sealed source sealed on disk.
    """
    return next((key for path in paths if os.path.isfile(path) and (key := sealed_by(read, path)) is not None), None)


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
    """Write *text* over *path*, sealed with *key*: checked in memory before the replace, and read back after it."""
    from .encryption import _replace_corpus_file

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
    key = sealed_key(path)
    if key is None and seal_with is None:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)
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


def write_text(path: str, text: str, key: Any = None) -> None:
    """Write *text* to *path*: plain as before with no *key*; sealed with *key* (the key of a sealed source) otherwise."""
    if key is not None:
        rewrite_text(path, text, key)
        return
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)

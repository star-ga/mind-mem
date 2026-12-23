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

from . import key_check

__all__ = [
    "append_text",
    "blocks_reader",
    "key_root",
    "open_sealed",
    "rewrite_text",
    "seal_of",
    "sealed_by",
    "sealed_key",
    "tail_by",
    "text_and_key",
    "text_by",
    "text_of",
    "write_fd",
    "write_lock",
    "write_text",
]


@contextlib.contextmanager
def write_lock(path: str, **lock: Any) -> Iterator[None]:
    """The rotation lock of the workspace of *path* when it has keys, then ``FileLock(path, **lock)``: the one order.

    A writer of a file that may be sealed takes this in place of the file's own lock, so a rotation never waits on
    the writer while the writer waits on the rotation. A folder with no keys of its own (the sandbox of a preview)
    holds a sealed file under the keys of the store that is open for it: then the lock is the one of that store.
    """
    from .mind_filelock import FileLock

    refusal = "a passphrase rotation of this workspace is still running: try again later; nothing was written"
    rotation: contextlib.AbstractContextManager[None] = contextlib.nullcontext()
    with contextlib.suppress(OSError):  # a file that cannot be opened is reported by the caller's own read
        root = key_root(path)
        keys = os.path.join(root, ".mind-mem-keys") if root is not None else ""
        if keys and os.path.isdir(keys):
            rotation = key_check.rotation_lock(keys, refusal)
        elif (key := sealed_key(path)) is not None:
            rotation = key_check.sealing(key)
    with rotation, FileLock(path, **lock):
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
    5. No ``mind-mem.json`` of its own or above, and a sealed file or a key folder in question: refused. A workspace that
       holds its own key folder (one that an older start made with no config) keeps it: its sealed files still open.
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
    elif config_above or (root is not None and keys) or not (keys or above or _sealed(path)):
        return root  # rule 5 does not hold: a config above, no key in question, or a workspace with its own key folder
    else:
        why = "no folder above it holds mind-mem.json"
    raise StoreRefused(
        f"the keys of {os.path.basename(path)!r} are not known: {why}; nothing was written", cause="start_failed", workspace=where
    )


def sealed_key(path: str) -> Any:
    """The key that opens *path*, or ``None`` when *path* is missing or plain.

    The key is the one of the store of the workspace that holds *path*.

    Raises:
        StoreRefused: *path* is sealed and that store has no key (no passphrase), or it cannot start.
    """
    return _store_key(path) if _sealed(path) else None


def _sealed(path: str) -> bool | None:
    """True when *path* opens with the ciphertext magic, False when it is plain, None when it is missing."""
    try:
        return _is_sealed(path)
    except FileNotFoundError:
        return None


def _is_sealed(path: str) -> bool:
    """Whether *path* opens with a ciphertext magic. A file that cannot be read raises: it is not called plain."""
    from .encryption import _MAGIC, has_magic
    from .file_share import open_bytes

    with open_bytes(path) as handle:
        return bool(has_magic(handle.read(len(_MAGIC))))


def _store_key(path: str) -> Any:
    """The key of the store of the workspace that holds the sealed file *path*; refuses as :func:`sealed_key` says."""
    from .storage.corpus_files import start_reader
    from .storage.refusal import StoreRefused

    root = key_root(path) or os.path.dirname(os.path.abspath(path))
    key = getattr(getattr(start_reader(root), "__self__", None), "_em", None)  # inside starts_once: the key that is there
    if key is None:
        raise StoreRefused(
            f"{os.path.basename(path)!r} is sealed and the store of its workspace has no key: set MIND_MEM_ENCRYPTION_PASSPHRASE",
            cause="passphrase_missing",
            workspace=root,
        )
    return key


def sealed_by(read: Any, path: str) -> Any:
    """The key of the store that *read* came from when *path* is sealed, else ``None``: no second store starts.

    *read* is the reader of a started store (see :func:`mind_mem.storage.corpus_files.reader_of`) that has just read
    *path*: on a sealed file only the encrypted store's reader gives blocks, so its key is there.
    """
    return getattr(getattr(read, "__self__", None), "_em", None) if _is_sealed(path) else None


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
    return text_and_key(path)[0]


def text_and_key(path: str) -> tuple[str, Any]:
    """The text of *path* as :func:`text_of` gives it, and its key (``None`` for a plain file), from one open.

    For a writer: a file that was sealed is written back sealed with that key (see :func:`write_fd`).
    """
    from .encryption import has_magic
    from .file_share import open_bytes

    with open_bytes(path) as handle:
        data = handle.read()
    key = _store_key(path) if has_magic(data) else None
    text = data.decode("utf-8") if key is None else _decoded(path, _opened(path, key, data))
    return text.replace("\r\n", "\n").replace("\r", "\n"), key


def write_fd(fd: int, text: str, key: Any = None) -> None:
    """Write *text* to the open file *fd* and close it: in text mode, or sealed with *key*. An empty text stays plain.

    The caller of a sealed write is inside :func:`write_lock`: asking for the rotation lock here, under the file lock
    of the caller, is the wrong order, so a write outside it raises and the file stays as it is.
    """
    if key is None or not text:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        return
    with os.fdopen(fd, "wb") as sealed:
        _may_seal(key)
        sealed.write(_checked_seal(text, key))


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
    from .encryption import _replace_corpus_file

    _may_seal(key)
    _replace_corpus_file(path, _checked_seal(text, key))
    if open_sealed(path, key) != text:
        raise ValueError(f"the sealed write of {os.path.basename(path)!r} did not read back as written")


def _may_seal(key: Any) -> None:
    """Refuse a sealed write outside the rotation lock, and one with a key that is not the workspace's key now."""
    if not key_check.holds(key):
        raise key_check.WorkspaceKeyError("a sealed write must hold the rotation lock before the file's lock; nothing was written")
    key_check.refuse(key)


def _checked_seal(text: str, key: Any) -> bytes:
    """*text* sealed with *key*, opened again in memory before any file is replaced."""
    data = bytes(key.encrypt(text.encode("utf-8")))
    if bytes(key.decrypt(data)) != text.encode("utf-8"):
        raise ValueError("the sealed bytes do not open to the text: nothing was written")
    return data


def append_text(path: str, text: str, *, seal_with: Any = None) -> None:
    """Append *text* to *path*: in text mode to a plain or missing file, as before; to a sealed file, whole and sealed.

    *seal_with* is the key of the source when *text* came from a sealed file: the target is then sealed too, a missing
    or plain one in the same write (its old text and *text*), so sealed text never lands plain on disk.
    """
    key = seal_with if seal_with is not None else sealed_key(path)
    if key is None:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)
        return
    try:
        old = open_sealed(path, key) if _is_sealed(path) else _plain_as_it_is(path)
    except FileNotFoundError:
        old = ""
    rewrite_text(path, old + text, key)


def _plain_as_it_is(path: str) -> str:
    """The text of the plain file *path* with its line ends as they are."""
    with open(path, encoding="utf-8", newline="") as handle:
        return handle.read()


def write_text(path: str, text: str, key: Any = None) -> None:
    """Write *text* to *path*: plain as before with no *key*; sealed with *key* (the key of a sealed source) otherwise.

    For a derived file that nobody else writes: it takes the rotation lock itself, so the caller holds no file lock.
    """
    if key is not None:
        with key_check.sealing(key):
            rewrite_text(path, text, key)
        return
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)

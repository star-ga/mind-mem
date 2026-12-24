# Copyright 2026 STARGA, Inc.
"""The local corpus files, read through the store that the factory chooses.

A reader of the local Markdown corpus outside the stores takes its store from
:func:`mind_mem.storage.corpus_store`. So a failed encrypted start refuses here,
before any corpus file is opened, and a sealed file goes through the decrypt
path of the store, not ``parse_file``. A walk whose blocks go to a derived file
takes :func:`unsealed_reader`: a sealed file gives it no block.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Callable, Collection, Iterable, Iterator
from typing import Any

from ..block_store import BlockStore, BlockStoreError
from ..path_redact import config_value

Reader = Callable[[str], list[dict[str, Any]]]

__all__ = [
    "Reader",
    "cli_door",
    "corpus_blocks",
    "corpus_files",
    "encryption_selected",
    "has_seal",
    "is_refusal",
    "is_workspace",
    "pass_refusal",
    "reader_of",
    "refusal_line",
    "scan_reader",
    "sealed_refusing_reader",
    "start_backend",
    "start_reader",
    "start_root",
    "starts_once",
    "block_reader",
    "held_store",
    "store_root",
    "unsealed_reader",
]


#: The readers of the stores that :func:`start_reader` started in the open :func:`starts_once`; None outside one.
_STARTED: contextvars.ContextVar[dict[tuple[str, str | None], Reader | None] | None] = contextvars.ContextVar("corpus_starts", default=None)


@contextlib.contextmanager
def starts_once(started: str | None = None, *, read: Reader | None = None) -> Iterator[None]:
    """In this block :func:`start_reader` starts the store of a workspace one time: one search asks one time if it can open.

    It keeps the reader of each store that started until the block ends, so the readers in the block share one key and
    none outlives it. A start that fails is not kept, so each later one refuses too. A block inside another shares its
    starts. :func:`scan_reader` always starts its own store.

    Args:
        started: A workspace whose store the caller started right before the block.
        read: The reader of that store (see :func:`reader_of`), which the block gives without a second start.
    """
    seen = _STARTED.get()
    mine: dict[tuple[str, str | None], Reader | None] = {} if seen is None else seen
    token = _STARTED.set(mine) if seen is None else None
    try:
        if started is not None:
            mine.setdefault((started, None), read)
        yield
    finally:
        if token is not None:
            _STARTED.reset(token)


def block_reader(workspace: str) -> Reader | None:
    """The reader that the open :func:`starts_once` keeps for *workspace*, or None: a nested search starts no other store."""
    started = _STARTED.get()
    return None if started is None else started.get((workspace, None))


def held_store(workspace: str) -> BlockStore | None:
    """The encrypted store whose reader the open :func:`starts_once` keeps for *workspace* when it is the configured one."""
    store = getattr(block_reader(workspace), "__self__", None)
    return store if store is not None and start_backend(workspace) == "encrypted" else None


def encryption_selected(backend: str) -> bool:
    """True when the encrypted store is selected: a passphrase is set, or *backend* is ``encrypted``.

    The one predicate of the selection; the plain path pays one environment read.
    """
    from ..block_store_encrypted import _passphrase

    return bool(_passphrase()) or backend == "encrypted"


def start_backend(workspace: str) -> str:
    """The backend that a start of *workspace* uses, from the config that the factory reads.

    A ``block_store`` section that is not usable (``"block_store": "encrypted"``) or a backend name that the factory
    does not know refuses with the cause ``start_failed``, with or without a passphrase, as
    :func:`mind_mem.storage.get_block_store` raises on it: never the plain store.

    Raises:
        BlockStoreError: the section is malformed or the backend is unknown.
    """
    from . import _SUPPORTED_BACKENDS, _block_store_section, _config_of
    from .refusal import StoreRefused

    section, error = _block_store_section(_config_of(workspace))
    backend = None if error else section.get("backend", "markdown")
    if backend not in _SUPPORTED_BACKENDS:
        why = f"a malformed block_store configuration ({error})" if error else f"an unknown block_store.backend={config_value(backend)!r}"
        raise StoreRefused(
            f"the store of {workspace!r} has {why}",
            cause="start_failed",
            workspace=workspace,
            field="block_store" if error else "block_store.backend",
        )
    return str(backend)


def is_refusal(exc: BaseException) -> bool:
    """True when *exc* is a refusal of the whole store, which no broad handler may turn into a note or an empty result.

    A failed encrypted start and a sealed file that does not decrypt are refusals.
    ``CorpusEncodingError`` is a ``BlockStoreError`` and a ``ValueError``: one
    unreadable file, which a walk skips as before. A ``StoreRefused`` is always a refusal, a wrong
    ``block_store`` section included, which is a ``ValueError`` too.
    """
    from .refusal import StoreRefused

    return isinstance(exc, StoreRefused) or (isinstance(exc, BlockStoreError) and not isinstance(exc, ValueError))


def pass_refusal(exc: BaseException) -> None:
    """Raise *exc* again when it is a refusal (see :func:`is_refusal`): the first statement of a broad handler on a read path."""
    if is_refusal(exc):
        raise exc


def reader_of(store: BlockStore) -> Reader:
    """The per-file reader of *store*: its decrypt path for the encrypted store, else :func:`sealed_refusing_reader`."""
    from ..block_store_encrypted import EncryptedBlockStore

    return store._parse_maybe_encrypted if isinstance(store, EncryptedBlockStore) else sealed_refusing_reader


def sealed_refusing_reader(path: str) -> list[dict[str, Any]]:
    """``parse_file`` for a store that cannot decrypt: a sealed file refuses instead of reading as no block.

    A plain file gives the blocks that ``parse_file`` gives, from one open. A sealed file raises ``StoreRefused``
    (``passphrase_missing``), which a walk does not skip, so the reply is the refusal and never the plain hits alone.
    """
    from ..block_parser import parse_bytes
    from ..encryption import has_magic
    from ..sealed_index import read_bytes

    data = read_bytes(path)  # one open: the bytes looked at are the bytes parsed
    if has_magic(data):
        from .refusal import refuse_sealed

        refuse_sealed(path)
    return parse_bytes(data, path)


def parse_read(reader: Reader, data: bytes, path: str) -> list[dict[str, Any]]:
    """The blocks of the plain bytes *data* of *path* as *reader* gives them, with no second open for a reader of the
    seam: each of them parses the bytes of a plain file. Any other reader reads the path itself."""
    from ..block_parser import parse_bytes, parse_file
    from ..block_store_encrypted import EncryptedBlockStore

    of_store = getattr(reader, "__func__", None) is EncryptedBlockStore._parse_maybe_encrypted
    return parse_bytes(data, path) if of_store or reader in (parse_file, sealed_refusing_reader) else reader(path)


def scan_reader(workspace: str) -> Reader:
    """Start the store of *workspace* and give the reader of an in-memory walk (the scan leg): it reads a sealed file.

    It starts its own store, inside :func:`starts_once` too. Its blocks never go to a derived file (see
    :func:`unsealed_reader`).

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start.
    """
    from . import corpus_store

    return reader_of(corpus_store(workspace))


def start_reader(workspace: str, *, root: str | None = None) -> Reader:
    """Start the store of *workspace*, then give its reader (see :func:`reader_of`): a sealed file reads through the store.

    A failed encrypted start refuses here, before the walk opens a file. A sealed
    file gives its blocks on the encrypted store and refuses (``passphrase_missing``)
    on a store that cannot decrypt: never no block. A walk whose blocks go to a
    derived file takes :func:`unsealed_reader`. A walk takes this reader one time
    and gives it to its helpers. Inside :func:`starts_once` a store that started is
    not started again: the block's reader is given.

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start.
    """
    from . import corpus_store

    started = _STARTED.get()
    read = None if started is None else started.get((workspace, root))
    if read is not None:
        return _shared(workspace, root, read)
    read = reader_of(corpus_store(workspace, root=root))
    if started is not None:
        started[(workspace, root)] = read
    return read


def _shared(workspace: str, root: str | None, read: Reader) -> Reader:
    """The reader of a store that started earlier in the open block: a shared start (one key), given as it is."""
    return read


def unsealed_reader(workspace: str, *, root: str | None = None) -> Reader:
    """Start the store of *workspace*, then give the reader of a walk whose blocks go to a derived file or a provider.

    A sealed file gives no block and nothing after its header is read: its text never reaches a derived file in the
    clear. A query on a workspace with sealed files is served by the scan leg, which reads them through the store.

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start.
    """
    read = start_reader(workspace, root=root)

    def unsealed(path: str) -> list[dict[str, Any]]:
        from ..encryption import _MAGIC, has_magic
        from ..file_share import open_bytes

        with open_bytes(path) as fh:
            if has_magic(fh.read(len(_MAGIC))):
                return []
        return read(path)

    return unsealed


def is_workspace(path: str) -> bool:
    """True when *path* can hold a file of the set: its config, or ANY corpus folder (see ``CORPUS_DIRS``)."""

    from ..corpus_registry import CORPUS_DIRS

    return os.path.isfile(os.path.join(path, "mind-mem.json")) or any(os.path.isdir(os.path.join(path, d)) for d in CORPUS_DIRS)


def store_root(path: str) -> str | None:
    """The workspace whose store a door starts for *path*, by the one rule of :func:`is_workspace`.

    *path* itself when it is a workspace, else the nearest folder above that holds *path* in its set: a folder
    with ``mind-mem.json``, or a workspace with *path* in one of its corpus folders (``mm vault scan $WS/decisions``,
    with or without the config). None when there is none: no file of the set is under *path*, so there is no store
    to start (and no key folder is made there).
    """

    from ..corpus_registry import CORPUS_DIRS

    if "\x00" in path:  # names no folder: there is no store to start, and the body refuses the argument
        return None
    here = os.path.realpath(path)
    if is_workspace(here):
        return here
    child, up = here, os.path.dirname(here)
    while up != child:
        if os.path.isfile(os.path.join(up, "mind-mem.json")) or (os.path.basename(child) in CORPUS_DIRS and is_workspace(up)):
            return up
        child, up = up, os.path.dirname(up)
    return None


def start_root(workspace: str) -> Reader | None:
    """Start the store of the workspace that holds *workspace* (see :func:`store_root`) and give reader S; None when there is none.

    The seam gives no reader without a start: with None, a walk starts the store of its own root.

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start.
    """

    root = store_root(workspace)
    if root is None:
        return None
    read = start_reader(root)
    return read if root == os.path.realpath(workspace) else None


def refusal_line(exc: BaseException, workspace: str) -> str:
    """The ``ERROR:`` line of a CLI refusal: the full message, the cause code and the workspace."""
    cause = getattr(exc, "cause", None) or "start_failed"
    return f"ERROR: {exc} (cause: {cause}; workspace: {getattr(exc, 'workspace', None) or workspace})"


@contextlib.contextmanager
def cli_door(*roots: str | None) -> Iterator[Reader | None]:
    """The door of a CLI entry, a wrapper: start the store of EACH root, run the body, and answer a refusal from any depth.

    *roots* are the folders that the entry serves, in order: each argument that names a folder, then the
    program's one environment-or-current-folder resolver when the entry uses it (``mm``: only for a verb that names
    no folder, so a named workspace never starts the current folder). A refusal, at the door or late
    in the body, prints :func:`refusal_line` on stderr and exits 1, never a traceback. Gives the reader of the
    first root when that root is a workspace itself, else None::

        with cli_door(args.workspace) as read:
            ...
    """
    import sys

    first: Reader | None = None
    try:
        started: set[str] = set()
        for i, path in enumerate(roots):
            root = store_root(path) if path else None
            if root is None or root in started:
                continue
            started.add(root)
            read = start_reader(root)
            if i == 0 and root == os.path.realpath(str(path)):
                first = read
        yield first
    except BlockStoreError as exc:
        if not is_refusal(exc):
            raise
        print(refusal_line(exc, next((r for r in roots if r), ".")), file=sys.stderr)
        raise SystemExit(1) from exc


def corpus_files(workspace: str, *, root: str | None = None) -> tuple[list[str], Reader]:
    """The corpus files of *workspace* and their reader, from one store start.

    *root* is the workspace root of a sub-root (see :func:`mind_mem.storage.corpus_store`).

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start.
    """
    from . import corpus_store

    store = corpus_store(workspace, root=root)
    return store.list_blocks(), reader_of(store)


def corpus_blocks(workspace: str, *, skip: Callable[[Exception], None]) -> list[dict[str, Any]]:
    """Every block of the corpus files of *workspace*; a file that fails to parse goes to *skip*.

    A refusal (see :func:`is_refusal`) is raised, never skipped.
    """
    paths, read = corpus_files(workspace)
    blocks: list[dict[str, Any]] = []
    for path in paths:
        try:
            blocks.extend(read(path))
        except Exception as exc:
            if is_refusal(exc):
                raise
            skip(exc)
    return blocks


def has_seal(path: str) -> bool:
    """True when the file at *path* opens with a ciphertext header. No text is read, so no store starts for it."""
    return seal_kind(path) != ""


def first_sealed(paths: Iterable[str]) -> str | None:
    """The first of *paths* that has a seal, or ``None``. No text is read, so no store starts for it."""
    return next((path for path in paths if has_seal(path)), None)


def file_of_block(workspace: str, paths: Iterable[str], wanted: Collection[str]) -> str | None:
    """The first of *paths*, the plain ones first, that holds a block with an id in *wanted*; ``None`` when none does."""
    read = start_reader(workspace)
    return next((path for path in sorted(paths, key=has_seal) if any(b.get("_id") in wanted for b in read(path))), None)


def seal_kind(path: str) -> str:
    """How the file at *path* is sealed: ``"passphrase"``, ``"key service"``, or ``""`` for a plain or missing file."""
    from ..encryption import _MAGIC, _MAGIC_KMS
    from ..file_share import open_bytes

    try:
        with open_bytes(path) as handle:
            return {_MAGIC: "passphrase", _MAGIC_KMS: "key service"}.get(handle.read(len(_MAGIC)), "")
    except OSError:
        return ""

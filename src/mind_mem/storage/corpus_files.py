# Copyright 2026 STARGA, Inc.
"""The local corpus files, read through the store that the factory chooses.

A reader of the local Markdown corpus outside the stores takes its store from
:func:`mind_mem.storage.corpus_store`. So a failed encrypted start refuses here,
before any corpus file is opened, and a sealed file goes through the decrypt
path of the store, not ``parse_file``.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Iterator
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
    "store_root",
]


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

    The file is read once: a plain file gives what ``parse_file`` gives (the same tolerant decode and newline
    translation), so a corpus with no sealed file reads the same bytes and opens no other file. A sealed file raises
    ``StoreRefused`` (``passphrase_missing``), which a walk does not skip, so the reply is the refusal and never the plain hits alone.
    """
    from ..block_parser import _parse_content
    from ..encryption import has_magic

    with open(path, "rb") as fh:
        raw = fh.read()
    if has_magic(raw):
        from .refusal import StoreRefused

        raise StoreRefused(
            f"{os.path.basename(path)} is a sealed corpus file and the store of this workspace cannot decrypt it: "
            "set block_store.backend to 'encrypted' and MIND_MEM_ENCRYPTION_PASSPHRASE to read it",
            cause="passphrase_missing",
            workspace=store_root(path) or os.path.dirname(path),
        )
    return _parse_content(raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n"), path)


def scan_reader(workspace: str) -> Reader:
    """Start the store of *workspace* and give the reader of an in-memory walk (the scan leg): it reads a sealed file.

    Nothing that this reader gives goes to disk: a walk whose blocks reach a derived file uses :func:`start_reader`.

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start.
    """
    from . import corpus_store

    return reader_of(corpus_store(workspace))


def start_reader(workspace: str, *, root: str | None = None) -> Reader:
    """Start the store of *workspace*, then give ``parse_file``: the reader of a walk whose blocks go to disk or a provider.

    A failed encrypted start refuses here, before the walk opens a file. A sealed
    file still gives no block (as before): its text never reaches a derived file
    in the clear. A walk takes this reader one time and gives it to its helpers.

    Raises:
        BlockStoreError: the encrypted store is selected and cannot start.
    """
    from ..block_parser import parse_file
    from . import corpus_store

    corpus_store(workspace, root=root)
    return parse_file


def is_workspace(path: str) -> bool:
    """True when *path* can hold a file of the set: its config, or ANY corpus folder (see ``CORPUS_DIRS``)."""
    import os

    from ..corpus_registry import CORPUS_DIRS

    return os.path.isfile(os.path.join(path, "mind-mem.json")) or any(os.path.isdir(os.path.join(path, d)) for d in CORPUS_DIRS)


def store_root(path: str) -> str | None:
    """The workspace whose store a door starts for *path*, by the one rule of :func:`is_workspace`.

    *path* itself when it is a workspace, else the nearest folder above that holds *path* in its set: a folder
    with ``mind-mem.json``, or a workspace with *path* in one of its corpus folders (``mm vault scan $WS/decisions``,
    with or without the config). None when there is none: no file of the set is under *path*, so there is no store
    to start (and no key folder is made there).
    """
    import os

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
    import os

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
    import os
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

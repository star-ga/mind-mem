# Copyright 2026 STARGA, Inc.
"""The local corpus files, read through the store that the factory chooses.

A reader of the local Markdown corpus outside the stores takes its store from
:func:`mind_mem.storage.corpus_store`. So a failed encrypted start refuses here,
before any corpus file is opened, and a sealed file goes through the decrypt
path of the store, not ``parse_file``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..block_store import BlockStore, BlockStoreError

Reader = Callable[[str], list[dict[str, Any]]]

__all__ = [
    "Reader",
    "cli_door",
    "cli_start",
    "corpus_blocks",
    "corpus_files",
    "encryption_selected",
    "is_refusal",
    "reader_of",
    "start_reader",
]


def encryption_selected(backend: str) -> bool:
    """True when the encrypted store is selected: a passphrase is set, or *backend* is ``encrypted``.

    The one predicate of the selection; the plain path pays one environment read.
    """
    from ..block_store_encrypted import _passphrase

    return bool(_passphrase()) or backend == "encrypted"


def is_refusal(exc: BaseException) -> bool:
    """True when *exc* is a refusal of the whole store, which no broad handler may turn into a note or an empty result.

    A failed encrypted start and a sealed file that does not decrypt are refusals.
    ``CorpusEncodingError`` is a ``BlockStoreError`` and a ``ValueError``: one
    unreadable file, which a walk skips as before.
    """
    return isinstance(exc, BlockStoreError) and not isinstance(exc, ValueError)


def reader_of(store: BlockStore) -> Reader:
    """The per-file reader of *store*: its decrypt path for the encrypted store, else ``parse_file``."""
    from ..block_parser import parse_file
    from ..block_store_encrypted import EncryptedBlockStore

    return store._parse_maybe_encrypted if isinstance(store, EncryptedBlockStore) else parse_file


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
    """True when *path* is a workspace (its config or its ``decisions/`` folder): a door starts only a workspace's store."""
    import os

    return os.path.isfile(os.path.join(path, "mind-mem.json")) or os.path.isdir(os.path.join(path, "decisions"))


def cli_start(workspace: str) -> Reader:
    """The start of a CLI door, which gives reader S (see :func:`start_reader`) to the walks of the command.

    A refusal prints ``ERROR:``, the full message, the cause and the workspace on stderr, and exits 1.
    """
    import sys

    from ..block_parser import parse_file

    if not is_workspace(workspace):
        return parse_file  # no workspace here: no store to start, and no key folder is made in a stray folder
    try:
        return start_reader(workspace)
    except BlockStoreError as exc:
        if not is_refusal(exc):
            raise
        cause = getattr(exc, "cause", "start_failed")
        print(f"ERROR: {exc} (cause: {cause}; workspace: {workspace})", file=sys.stderr)
        raise SystemExit(1) from exc


def cli_door(args: Any) -> Any:
    """The door of a CLI program: start the store of its ``workspace`` argument (else ``$MIND_MEM_WORKSPACE``, else ``.``).

    A refusal is :func:`cli_start`'s answer. Returns *args*, so ``args = cli_door(parser.parse_args(argv))``.
    """
    import os

    workspace = getattr(args, "workspace", None) or os.environ.get("MIND_MEM_WORKSPACE", "").strip() or "."
    cli_start(os.path.abspath(workspace))
    return args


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

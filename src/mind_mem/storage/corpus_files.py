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

__all__ = ["Reader", "corpus_blocks", "corpus_files", "is_refusal", "reader_of"]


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

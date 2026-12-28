# Copyright 2026 STARGA, Inc.
"""The corpora an erase reads and writes: the workspace root and every namespace a user surface serves.

A user tool or resource serves blocks from the root corpus and, on a Markdown-family
backend, from ``shared/``, each ``agents/<id>/`` and each declared custom namespace
(the roots :func:`mind_mem.sqlite_index._namespace_roots` indexes). An erase that read
only the root corpus left a block derived from the erased text served from a namespace.
So the closure reads every one of these corpora, and each derived block is tombstoned
through the store of the corpus that holds it.

Fail closed. A corpus that cannot be read, or a held copy that cannot be tombstoned
(ciphertext under a namespace root, a copy outside the canonical file the store
writes, two copies in one corpus), refuses the whole delete before its authorisation
row, so nothing is written and nothing is removed. An id that no corpus holds is
not a block: nothing serves it, and it is reported apart from the tombstones.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from .derivation_closure import ClosureRefused, is_tombstoned


@dataclass(frozen=True)
class Corpus:
    """One corpus a user surface serves: its namespace (``""`` is the root), its store and its directory."""

    namespace: str
    store: Any
    root: str | None
    writable: bool = True

    @property
    def label(self) -> str:
        return self.namespace or "the workspace root"


@dataclass(frozen=True)
class Copy:
    """One stored copy of a block id: the corpus that holds it, its file (``None`` for a row store) and its status."""

    corpus: Corpus
    path: str | None
    status: object


def corpora(workspace: str, store: Any = None) -> tuple[Corpus, ...]:
    """The root corpus, then each namespace corpus of a Markdown-family backend, in a fixed order.

    *store* is the store of the door. An encrypted one is used again, so one delete derives its key one time.
    """
    from .block_store_encrypted import EncryptedBlockStore
    from .storage import _MARKDOWN_BACKENDS, _backend_name, get_block_store

    base = os.path.realpath(workspace)
    if isinstance(store, EncryptedBlockStore):
        store.invalidate_cache()  # a file made since the door's read is read too
    else:  # a new row store: the plan marks its instance (see _rows)
        store = get_block_store(workspace)
    root = Corpus("", store, base)
    if _backend_name(workspace) not in _MARKDOWN_BACKENDS:
        return (root,)  # a row store holds every namespace's blocks itself
    from .sqlite_index import _namespace_roots

    return (root, *(_namespace_corpus(workspace, store, ns, os.path.join(base, *ns.split("/"))) for ns in _namespace_roots(workspace)))


def _namespace_corpus(workspace: str, root_store: Any, namespace: str, path: str) -> Corpus:
    """A namespace corpus, read with the key of *root_store*. Its ciphertext is not writable here."""
    from .block_store_encrypted import EncryptedBlockStore
    from .storage import _corpus_has_ciphertext, corpus_store

    if isinstance(root_store, EncryptedBlockStore):
        return Corpus(namespace, root_store.beside(path), path, writable=not _corpus_has_ciphertext(path))
    return Corpus(namespace, corpus_store(path, root=workspace), path)


def _files(corpus: Corpus) -> Iterator[tuple[str | None, list[dict[str, Any]]]]:
    """``(file, blocks)`` per corpus file; one ``(None, every row)`` for a row store."""
    from .block_store import MarkdownBlockStore
    from .block_store_encrypted import EncryptedBlockStore
    from .storage.corpus_files import reader_of

    store = corpus.store
    if not isinstance(store, (MarkdownBlockStore, EncryptedBlockStore)):  # an encrypted root keeps each file path
        yield None, _rows(store)
        return
    read = reader_of(store)
    for path in store.list_blocks():
        yield path, read(path)


def _rows(store: Any) -> list[dict[str, Any]]:
    """Every row of a row store, from the primary (a write decision), read as its schema stands.

    An erase plan runs no schema bootstrap: the bootstrap of a fresh Postgres instance creates a dropped
    deletion journal again, and the delete then met a new empty journal, not the missing one. Only a
    schema that cannot be read as it stands is bootstrapped, as the first read of any instance does.
    This holds for every instance the store reads through: the store, its primary and each replica.
    """
    from .block_create import BlockStoreError
    from .read_own_write import get_all_current

    fresh = [part for part in _instances(store) if getattr(part, "_schema_ready", None) is False]
    for part in fresh:
        part._schema_ready = True  # this plan owns the instance: no other caller reads it
    try:
        return get_all_current(store, active_only=False)
    except BaseException as exc:
        for part in fresh:
            part._schema_ready = False  # whatever stopped this read, a later read of the instance runs its bootstrap
        if not isinstance(exc, BlockStoreError):
            raise
        return get_all_current(store, active_only=False)


def _instances(store: Any) -> tuple[Any, ...]:
    """*store* and every store instance it reads through: its primary and each replica."""
    replicas = tuple(getattr(rep, "store", None) for rep in getattr(store, "_replicas", ()) or ())
    return (store, getattr(store, "_primary", None), *replicas)


def corpus_copies(cs: Iterable[Corpus]) -> tuple[list[dict[str, Any]], dict[str, list[Copy]]]:
    """Every block of every corpus, and ``id -> its copies``. Raises :class:`ClosureRefused` on a read error."""
    from .block_create import BlockStoreError

    blocks: list[dict[str, Any]] = []
    copies: dict[str, list[Copy]] = {}
    for corpus in cs:
        try:
            for path, parsed in _files(corpus):
                for block in parsed:
                    blocks.append(block)
                    if block_id := str(block.get("_id") or ""):
                        copies.setdefault(block_id, []).append(Copy(corpus, path, block.get("Status")))
        except (OSError, UnicodeDecodeError, ValueError, BlockStoreError) as exc:
            raise ClosureRefused(f"refusing the erase: {corpus.label} cannot be read", ", so its closure is unknown", exc) from exc
    return blocks, copies


def unwritable(block_id: str, held: Iterable[Copy]) -> str | None:
    """Why the copies of *block_id* that are not yet tombstoned cannot all be tombstoned, or ``None``."""
    from .block_store import _resolve_block_file

    held = tuple(held)
    # every copy counts, a tombstoned one too: a write reaches the first copy of the id in its corpus, whatever its status
    per_corpus = Counter(copy.corpus.namespace for copy in held)
    for copy in (copy for copy in held if not is_tombstoned(copy.status)):
        where = f"derived block {block_id} in {copy.corpus.label}"
        if not copy.corpus.writable:
            return f"{where} is ciphertext under a namespace root, which an erase cannot tombstone"
        if per_corpus[copy.corpus.namespace] > 1:
            return f"{where} has more than one copy there, and one write reaches only one"
        if copy.path is not None and copy.corpus.root is not None:
            target = _resolve_block_file(copy.corpus.root, block_id)
            if target is None or os.path.realpath(target) != os.path.realpath(copy.path):
                return f"{where} is outside the canonical file a write reaches ({os.path.basename(copy.path)})"
    return None


def in_root(copies: Mapping[str, Iterable[Copy]], ids: Iterable[str]) -> tuple[str, ...]:
    """The sorted ids of *ids* that the root corpus holds, whatever their status: the blocks a delete door removes."""
    return tuple(bid for bid in sorted(ids) if any(not copy.corpus.namespace for copy in copies.get(bid, ())))


def other_copies(copies: Mapping[str, Iterable[Copy]], ids: Iterable[str]) -> dict[str, list[str]]:
    """``id -> the sorted namespaces that hold a live copy``, for each id of *ids* that has one. No delete door removes these."""
    live = {copy_id: [copy for copy in copies.get(copy_id, ()) if not is_tombstoned(copy.status)] for copy_id in sorted(ids)}
    names = {bid: sorted({copy.corpus.namespace for copy in held if copy.corpus.namespace}) for bid, held in live.items()}
    return {bid: spaces for bid, spaces in names.items() if spaces}


def still_live(copies: Mapping[str, Iterable[Copy]]) -> list[str]:
    """The ids of *copies* that a new read of the corpora holding them finds with a copy that is not a tombstone.

    The check after the tombstone writes, apart from :func:`unwritable`: a write that reached another
    copy than the live one (a twin, a file the plan misread) leaves the id served, and this finds it.
    """
    touched = {copy.corpus.namespace: copy.corpus for held in copies.values() for copy in held}
    _blocks, now = corpus_copies(touched[namespace] for namespace in sorted(touched))
    return sorted(bid for bid in copies if any(not is_tombstoned(copy.status) for copy in now.get(bid, ())))


__all__ = ["Copy", "Corpus", "corpora", "corpus_copies", "in_root", "other_copies", "still_live", "unwritable"]

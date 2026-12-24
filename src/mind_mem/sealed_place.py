# Copyright 2026 STARGA, Inc.
"""Where a text that came out of a sealed file may go: the one place that decides it.

A door opens a sealed file, works on its text and keeps something beside the corpus: a log of queries, the journal of an
apply, a row of the graph, a captured signal. In a workspace that holds a sealed corpus file such a place is sealed too,
or it holds an id and a digest and no text. In a workspace with no sealed file every place is written as before.

* :func:`place_key` gives the key for a place that keeps the text, sealed.
* :func:`logged_query` gives what a log of queries keeps: the text, or its digest.
* :func:`seal_target` seals a corpus file before the text of a sealed source is written to it.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterable, Iterator
from typing import Any

from .corpus_registry import CORPUS_DIRS
from .sealed_index import is_sealed

__all__ = [
    "DIGEST",
    "digest_logged_queries",
    "holds_sealed",
    "key_of",
    "logged_digest",
    "logged_query",
    "place_key",
    "seal_target",
    "text_files",
]

#: The folders whose Markdown files can be sealed and are read by a door: the corpus and the daily logs.
_FOLDERS = (*CORPUS_DIRS, "memory")

#: The start of a logged query that is a digest: :func:`mind_mem.recall_digests.query_hash` of the text follows.
DIGEST = "digest:"


def holds_sealed(workspace: str) -> bool:
    """True when a corpus file or a daily log of *workspace* is sealed. With no salt there is none, and no file is opened."""
    if not os.path.isfile(os.path.join(workspace, ".mind-mem-keys", "salt")):
        return False
    return any(is_sealed(path) for path in text_files(workspace))


def text_files(workspace: str) -> Iterator[str]:
    """Each Markdown file of *workspace* that can be sealed and is read by a door."""
    for folder in _FOLDERS:
        for root, dirs, names in os.walk(os.path.join(workspace, folder)):
            dirs[:] = sorted(d for d in dirs if d != "applied")  # snapshots: copies of files that are looked at here
            yield from (os.path.join(root, name) for name in sorted(names) if name.endswith(".md"))


def place_key(workspace: str) -> Any:
    """The key for a place of *workspace* that keeps the text of its records: ``None`` when no corpus file is sealed.

    Raises:
        StoreRefused: a corpus file is sealed and the store of the workspace has no key: the text is not written plain.
    """
    return key_of(workspace, None, os.path.join(workspace, CORPUS_DIRS[0])) if holds_sealed(workspace) else None


def key_of(workspace: str, store: Any, sealed: str) -> Any:
    """The key of *store*, or of the store of *workspace* when none is given; refused, with the name of *sealed*, without one."""
    from .storage.corpus_files import start_reader
    from .storage.refusal import refuse_sealed

    key = getattr(store if store is not None else getattr(start_reader(workspace), "__self__", None), "_em", None)
    if key is None:
        refuse_sealed(sealed)
    return key


def logged_query(workspace: str, text: str) -> str:
    """What a log keeps of the search words *text*: the words, or their digest in a workspace that holds a sealed file.

    A proposal searches with its own statement, so the search words can be the text of a record.
    """
    if not text or not holds_sealed(workspace):
        return text
    from .recall_digests import query_hash

    return DIGEST + query_hash(text)


def logged_digest(logged: str) -> str | None:
    """The query digest that the log keeps in place of the text, or ``None`` when *logged* is the text itself."""
    return logged[len(DIGEST) :] if logged.startswith(DIGEST) else None


def digest_logged_queries(conn: sqlite3.Connection) -> int:
    """Replace each logged search text of the index database by its digest; return how many texts. The seal run does this."""
    from .recall_digests import query_hash

    changed = 0
    for table in ("retrieval_log", "calibration_feedback"):
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone() is None:
            continue
        texts = conn.execute(f"SELECT DISTINCT query_text FROM {table}").fetchall()  # nosec B608 - a literal name
        for (text,) in texts:
            if text and not text.startswith(DIGEST):
                conn.execute(f"UPDATE {table} SET query_text = ? WHERE query_text = ?", (DIGEST + query_hash(text), text))  # nosec B608
                changed += 1
    return changed


def seal_target(workspace: str, sources: Iterable[str], target: str, store: Any = None) -> None:
    """Seal the corpus file *target* when one of *sources* is sealed and *target* is plain: called before the write that follows.

    The store keeps a sealed file sealed, so the text of a source is never plain in *target*. *store* is the store that
    does the write, when the caller started it.

    Raises:
        StoreRefused: the store has no key: nothing of the source is written.
    """
    source = next((path for path in sources if is_sealed(path)), None)
    if source is None or not os.path.isfile(target) or is_sealed(target):
        return
    from .sealed_purge import seal_one

    key = key_of(workspace, store, source)
    root = os.path.realpath(workspace)
    seal_one(workspace, key, target, os.path.relpath(os.path.realpath(target), root).replace(os.sep, "/"))

"""Sealed corpus files and the recall index.

A sealed file is a corpus file that opens with the ciphertext header of the
store's own cipher. ``recall.db`` is a plain SQLite file, so the index holds
nothing that the parser read from a sealed file: no block or namespace row,
no FTS row, no fact card, no xref or supersede edge, no vector and no access
row. The builder reads the header before each parse; for a sealed file it
removes that file's rows from each table, keeps the ``file_state`` row (so an
unchanged sealed file is not visited again) and writes no content row. The
count of sealed corpus files is stored in ``meta`` under
:data:`SEALED_COUNT_KEY`, and the build summary and ``index_status`` report it.

The builder needs no passphrase: a header read decides, and nothing is
decrypted here. A query on a workspace with a sealed count above zero is
served by the scan leg, which reads sealed files through the store's decrypt
path.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextvars import ContextVar
from typing import Any

from .encryption import has_magic
from .sqlite_uri import read_only_uri

#: ``meta`` key that holds the count of sealed corpus files at the last build.
SEALED_COUNT_KEY = "sealed_files"
#: Present while a build may have stored a count above 0. Written before such a
#: count is stored; removed only by a build whose count follows a stored 0, so a
#: rolled-back build never leaves a count above 0 with no marker. With no marker,
#: a query reads no count and opens nothing for it.
MARKER_REL = os.path.join(".mind-mem-index", "sealed_files")

# Longest ciphertext magic is 6 bytes; read a little more so a future magic
# of up to 16 bytes is still seen.
_HEADER_BYTES = 16

# Tables keyed by block id that hold text or values derived from a block.
_ID_TABLES = ("block_vectors", "block_meta")


#: Within :func:`one_header_read`, the answer of :func:`is_sealed` for each file, keyed by its path, size and mtime.
_HEADERS: ContextVar[dict[tuple[str, int, int], bool] | None] = ContextVar("mind_mem_sealed_headers", default=None)


@contextlib.contextmanager
def one_header_read() -> Iterator[None]:
    """Within the block, each file's header is read once: a build asks :func:`is_sealed` of a file more than once."""
    token = _HEADERS.set({})
    try:
        yield
    finally:
        _HEADERS.reset(token)


def is_sealed(path: str) -> bool:
    """True when the file at *path* opens with a ciphertext header."""
    from .file_share import open_bytes  # waits out a replace of the file, as every corpus read does

    memo, key = _HEADERS.get(), None
    if memo is not None:
        try:
            st = os.stat(path)
        except OSError:
            return False
        key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)  # a file that changes is read again
        if key in memo:
            return memo[key]
    try:
        with open_bytes(path) as fh:
            head = fh.read(_HEADER_BYTES)
    except OSError:
        return False
    if memo is not None and key is not None:
        memo[key] = has_magic(head)
    return has_magic(head)


def _file_ids(conn: sqlite3.Connection, rel_path: str) -> list[str]:
    """Ids of the blocks that the index holds for *rel_path*, children included."""
    ids: set[str] = set()
    for sql in (
        "SELECT id FROM blocks WHERE file = ?",
        "SELECT block_id FROM index_meta WHERE file_path = ?",
        "SELECT id FROM ns_blocks WHERE file = ?",
    ):
        ids.update(str(r[0]) for r in conn.execute(sql, (rel_path,)))
    if ids:
        _bind(conn, ids)
        ids.update(str(r[0]) for r in conn.execute("SELECT id FROM blocks WHERE parent_id IN (SELECT id FROM _purge_ids)"))
    return sorted(ids)


def _bind(conn: sqlite3.Connection, ids: Iterable[str]) -> None:
    """Put *ids* in the temporary table ``_purge_ids``: a statement reads them from it, whatever their number."""
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS _purge_ids (id TEXT PRIMARY KEY)")
    conn.execute("DELETE FROM _purge_ids")
    conn.executemany("INSERT OR IGNORE INTO _purge_ids VALUES (?)", [(i,) for i in sorted(ids)])


def _fts_tables(conn: sqlite3.Connection) -> list[str]:
    names = ["blocks_fts", "blocks_fts_withheld", "blocks_fts_facts", "blocks_fts_facts_withheld"]
    present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    return [n for n in names if n in present]


def purge_file(conn: sqlite3.Connection, rel_path: str, parsed_ids: Iterable[str] = (), workspace: str | None = None) -> int:
    """Remove every row of *rel_path* from each index table; keep ``file_state``.

    The ids are those that the index holds for the file, and *parsed_ids*, the ids parsed from the file now: a row of
    one of those whose file is *rel_path* or a file that is gone from *workspace* (a file renamed after the build) goes
    too. The ids are bound through a temporary table, so a file of any size fits in one statement. Returns the number
    of block ids removed. Rows keyed only by block id (vectors, access rows) are removed when no other file still holds
    a block with that id.
    """
    ids = set(_file_ids(conn, rel_path))
    extra = sorted(set(parsed_ids) - ids)
    moved: list[tuple[str, str]] = []  # (id, file) of a row of a parsed id whose file is gone
    if extra and workspace is not None:
        root = os.path.abspath(workspace)
        _bind(conn, extra)
        for bid, file in conn.execute("SELECT id, file FROM blocks WHERE id IN (SELECT id FROM _purge_ids)").fetchall():
            if file == rel_path or not file or not os.path.isfile(os.path.join(root, *str(file).split("/"))):
                ids.add(str(bid))
                moved.append((str(bid), str(file or "")))
    _bind(conn, ids)
    chosen = "SELECT id FROM _purge_ids"
    if ids:  # a block of another file with the same id stays
        conn.execute(f"DELETE FROM blocks WHERE id IN ({chosen}) AND (file = ? OR parent_id IN ({chosen}))", (rel_path,))  # nosec B608
        conn.executemany("DELETE FROM blocks WHERE id = ? AND coalesce(file, '') = ?", moved)
        for table in _fts_tables(conn):
            conn.execute(f"DELETE FROM {table} WHERE block_id IN ({chosen})")  # nosec B608 - fixed table names
        conn.execute(f"DELETE FROM xref_edges WHERE src IN ({chosen}) OR dst IN ({chosen})")  # nosec B608
    conn.execute("DELETE FROM index_meta WHERE file_path = ?", (rel_path,))
    conn.execute("DELETE FROM supersede_edges WHERE source_file = ?", (rel_path,))
    for (table,) in conn.execute("SELECT fts_table FROM ns_fts_tables").fetchall():
        conn.execute(f"DELETE FROM {table} WHERE file = ?", (rel_path,))  # nosec B608 - names from ns_fts_tables
    conn.execute("DELETE FROM ns_blocks WHERE file = ?", (rel_path,))
    if ids:
        unheld = "id NOT IN (SELECT id FROM blocks) AND id NOT IN (SELECT id FROM ns_blocks)"
        for table in _ID_TABLES:
            conn.execute(f"DELETE FROM {table} WHERE id IN ({chosen}) AND {unheld}")  # nosec B608 - fixed names
    conn.execute("DELETE FROM _purge_ids")
    for gone in sorted({f for _bid, f in moved if f and f != rel_path}):  # the old path of a renamed file: all its rows go
        purge_file(conn, gone)
    return len(ids)


def purge_gone(conn: sqlite3.Connection, workspace: str) -> dict[str, list[str]]:
    """Remove the rows of each file that the index names and that is gone from *workspace*; return each with its ids."""
    root = os.path.abspath(workspace)
    named: set[str] = set()
    for sql in ("SELECT DISTINCT file FROM blocks", "SELECT DISTINCT file_path FROM index_meta", "SELECT DISTINCT file FROM ns_blocks"):
        named.update(str(r[0]) for r in conn.execute(sql) if r[0])
    gone = {rel: _file_ids(conn, rel) for rel in sorted(named) if not os.path.isfile(os.path.join(root, *rel.split("/")))}
    for rel in gone:
        purge_file(conn, rel)
    return gone


def drop_sealed_sources(workspace: str, blocks: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """*blocks* less those whose ``_source_file`` is a sealed file: a derived store on disk takes none."""
    sealed: dict[str, bool] = {}
    kept: list[dict[str, Any]] = []
    for block in blocks:
        source = block.get("_source_file")
        if isinstance(source, str) and source:
            if source not in sealed:
                path = os.path.join(workspace, source)
                sealed[source] = os.path.isfile(path) and is_sealed(path)
            if sealed[source]:
                continue
        kept.append(block)
    return kept


def read_bytes(path: str) -> bytes:
    """The bytes of *path* in one open, as every corpus read waits out a replace of the file."""
    from .file_share import open_bytes

    with open_bytes(path) as fh:
        return fh.read()


def parse_unless_sealed(path: str, parse: Callable[[str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Parse *path* from one read of its bytes; a sealed file gives no block.

    *parse* is the reader that the caller started (a failed start of its store refused already). A plain file is
    parsed from the bytes that were looked at when *parse* is a reader of plain files (``parse_file`` or the reader
    that refuses a sealed file), so a seal between a look and a second open cannot make the file read as no block.
    """
    from .storage.corpus_files import parse_read

    memo = _HEADERS.get()
    try:
        st = os.stat(path) if memo is not None else None  # before the read: a file that changes after it is looked at again
        data = read_bytes(path)
    except FileNotFoundError:
        return []
    if memo is not None and st is not None:  # the header of this read answers the sealed count of the same build
        memo[(os.path.abspath(path), st.st_size, st.st_mtime_ns)] = has_magic(data)
    return [] if has_magic(data) else parse_read(parse, data, path)


def purge_sealed(conn: sqlite3.Connection, workspace: str, rows: Iterable[tuple[str, str]], removed: list[int] | None = None) -> int:
    """Remove the rows of each sealed file among *rows*, store the count in ``meta``, return it.

    *rows* are the ``(label, rel_path)`` pairs of the corpus walk. Run before
    the build clears or visits any file, so the ids of a file that was indexed
    plain and then sealed are still known when its rows are removed.
    """
    root = os.path.abspath(workspace)
    sealed = sorted({rel for _label, rel in rows if is_sealed(os.path.join(root, *rel.split("/")))})
    for rel in sealed:
        n = purge_file(conn, rel)
        if removed is not None:
            removed.append(n)  # the caller drops the bytes of the removed rows once its transaction commits
    return store_count(conn, root, len(sealed))


def store_count(conn: sqlite3.Connection, workspace: str, n: int) -> int:
    """Store *n* as the sealed count in ``meta`` and keep the marker beside the index in step; return *n*.

    The one writer of the count. The marker is written before a count above 0
    is stored and removed only when the count it follows is also 0.
    """
    marker = os.path.join(os.path.abspath(workspace), MARKER_REL)
    if n:
        with open(marker, "a", encoding="utf-8"):
            pass
    elif stored_count(conn) == 0 and os.path.exists(marker):
        os.remove(marker)
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (SEALED_COUNT_KEY, str(n)))
    return n


def stored_count(conn: sqlite3.Connection) -> int:
    """The sealed count of the last build, 0 when none was stored."""
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (SEALED_COUNT_KEY,)).fetchone()
    except sqlite3.OperationalError:
        return 0
    try:
        return int(row[0]) if row else 0
    except (TypeError, ValueError):
        return 0


#: The fixed sentence a reply carries when the scan leg served because the
#: index holds sealed files. ``{n}`` is the sealed count of the last build.
SCAN_SERVED = "{n} sealed corpus files are not in the index. The scan leg served this query through the decrypt path of the store."


def scan_served(n: int, *, counted: bool = True) -> str:
    """:data:`SCAN_SERVED` for *n*; with *counted* false (a bound agent) the sentence names no number."""
    return SCAN_SERVED.format(n=n) if counted else SCAN_SERVED.replace("{n} sealed", "Sealed")


def leg_not_covered(leg: str, n: int, *, counted: bool = True) -> str:
    """The fixed sentence for a leg that reads a store on disk and so cannot cover sealed files."""
    return f"The {leg} leg does not cover {n} sealed corpus files." if counted else f"The {leg} leg does not cover the sealed corpus files."


def index_sealed_count(workspace: str) -> int:
    """The sealed count stored by the last build of *workspace*'s index; 0 with no index.

    Opens ``recall.db`` read-only and reads one ``meta`` row, only while the
    marker beside the index is present. With no index or no marker nothing is opened.
    """
    root = os.path.abspath(workspace)
    path = os.path.join(root, ".mind-mem-index", "recall.db")
    if not os.path.isfile(path) or not os.path.isfile(os.path.join(root, MARKER_REL)):
        return 0
    try:
        conn = sqlite3.connect(read_only_uri(path), uri=True)
    except sqlite3.Error:
        return 0
    try:
        return stored_count(conn)
    finally:
        conn.close()


def hybrid_warnings(n: int, config: dict[str, Any] | None, *, counted: bool = True) -> list[str]:
    """The sentences of a hybrid reply on a workspace whose index holds *n* sealed files.

    The lexical leg was served by the scan leg; the vector leg reads its store
    on disk, and so does the knowledge-graph leg when it is on.
    """
    if not n:
        return []
    out = [scan_served(n, counted=counted), leg_not_covered("vector", n, counted=counted)]
    try:
        from .kg_fusion import is_kg_fusion_enabled

        if is_kg_fusion_enabled(config or {}):
            out.append(leg_not_covered("knowledge-graph", n, counted=counted))
    except ImportError:  # pragma: no cover - optional leg
        pass
    return out


__all__ = [
    "SCAN_SERVED",
    "read_bytes",
    "one_header_read",
    "scan_served",
    "SEALED_COUNT_KEY",
    "store_count",
    "drop_sealed_sources",
    "hybrid_warnings",
    "index_sealed_count",
    "is_sealed",
    "leg_not_covered",
    "parse_unless_sealed",
    "purge_file",
    "purge_sealed",
    "stored_count",
]

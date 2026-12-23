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

import os
import sqlite3
from collections.abc import Callable, Iterable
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


def is_sealed(path: str) -> bool:
    """True when the file at *path* opens with a ciphertext header."""
    from .file_share import open_bytes  # waits out a replace of the file, as every corpus read does

    try:
        with open_bytes(path) as fh:
            head = fh.read(_HEADER_BYTES)
    except OSError:
        return False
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
        marks = ",".join("?" for _ in ids)
        children = conn.execute(f"SELECT id FROM blocks WHERE parent_id IN ({marks})", sorted(ids))  # nosec B608 - placeholders only
        ids.update(str(r[0]) for r in children)
    return sorted(ids)


def _fts_tables(conn: sqlite3.Connection) -> list[str]:
    names = ["blocks_fts", "blocks_fts_withheld", "blocks_fts_facts", "blocks_fts_facts_withheld"]
    present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    return [n for n in names if n in present]


def purge_file(conn: sqlite3.Connection, rel_path: str) -> int:
    """Remove every row of *rel_path* from each index table; keep ``file_state``.

    Returns the number of block ids that the index held for the file. Rows
    keyed only by block id (vectors, access rows) are removed when no other
    file still holds a block with that id.
    """
    ids = _file_ids(conn, rel_path)
    if ids:
        marks = ",".join("?" for _ in ids)
        conn.execute(f"DELETE FROM blocks WHERE id IN ({marks}) AND (file = ? OR parent_id IN ({marks}))", [*ids, rel_path, *ids])  # nosec B608
        for table in _fts_tables(conn):
            conn.execute(f"DELETE FROM {table} WHERE block_id IN ({marks})", ids)  # nosec B608 - fixed table names
        conn.execute(f"DELETE FROM xref_edges WHERE src IN ({marks}) OR dst IN ({marks})", ids + ids)  # nosec B608
    conn.execute("DELETE FROM index_meta WHERE file_path = ?", (rel_path,))
    conn.execute("DELETE FROM supersede_edges WHERE source_file = ?", (rel_path,))
    for (table,) in conn.execute("SELECT fts_table FROM ns_fts_tables").fetchall():
        conn.execute(f"DELETE FROM {table} WHERE file = ?", (rel_path,))  # nosec B608 - names from ns_fts_tables
    conn.execute("DELETE FROM ns_blocks WHERE file = ?", (rel_path,))
    if ids:
        marks = ",".join("?" for _ in ids)
        for table in _ID_TABLES:
            conn.execute(
                f"DELETE FROM {table} WHERE id IN ({marks}) AND id NOT IN (SELECT id FROM blocks) AND id NOT IN (SELECT id FROM ns_blocks)",  # nosec B608
                ids,
            )
    return len(ids)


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


def parse_unless_sealed(path: str, parse: Callable[[str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Parse *path*; a sealed file gives no block, and nothing after its header is read."""
    if is_sealed(path):
        return []
    return parse(path)


def purge_sealed(conn: sqlite3.Connection, workspace: str, rows: Iterable[tuple[str, str]]) -> int:
    """Remove the rows of each sealed file among *rows*, store the count in ``meta``, return it.

    *rows* are the ``(label, rel_path)`` pairs of the corpus walk. Run before
    the build clears or visits any file, so the ids of a file that was indexed
    plain and then sealed are still known when its rows are removed.
    """
    root = os.path.abspath(workspace)
    sealed = sorted({rel for _label, rel in rows if is_sealed(os.path.join(root, *rel.split("/")))})
    for rel in sealed:
        purge_file(conn, rel)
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


def leg_not_covered(leg: str, n: int) -> str:
    """The fixed sentence for a leg that reads a store on disk and so cannot cover sealed files."""
    return f"The {leg} leg does not cover {n} sealed corpus files."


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


def hybrid_warnings(n: int, config: dict[str, Any] | None) -> list[str]:
    """The sentences of a hybrid reply on a workspace whose index holds *n* sealed files.

    The lexical leg was served by the scan leg; the vector leg reads its store
    on disk, and so does the knowledge-graph leg when it is on.
    """
    if not n:
        return []
    out = [SCAN_SERVED.format(n=n), leg_not_covered("vector", n)]
    try:
        from .kg_fusion import is_kg_fusion_enabled

        if is_kg_fusion_enabled(config or {}):
            out.append(leg_not_covered("knowledge-graph", n))
    except ImportError:  # pragma: no cover - optional leg
        pass
    return out


__all__ = [
    "SCAN_SERVED",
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

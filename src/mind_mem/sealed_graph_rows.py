"""Graph rows of a corpus file move into a sealed record before the file is sealed.

The knowledge graph (``memory/knowledge_graph.db``) keeps the subject and the
object of each edge, of each staged edge proposal and of each entity as text.
When ``encrypt_workspace`` seals a corpus file, the rows that a block of that
file produced would keep that text in plain form beside the sealed file. They
are not dropped: an edge can carry a human review (``origin = hitl_approved``)
that a later extraction cannot give back. They move instead, sealed under the
key that seals the corpus file, to one record per file in
``memory/graph_sealed_rows.jsonl``.

What moves, for a file whose blocks have the ids *ids*: each row of ``edges``
and of ``edge_proposals`` whose ``source_block_id`` names one of those blocks
(the block id itself, or a sub-id ``<id>::...``), then each entity that a moved
edge names and that no row that stays names, with its aliases. The two merge
tables stay as they are.

The order, for each file: append the sealed line and flush it, delete the rows
in one transaction, drop the bytes that the deleted rows leave in free pages and
in the WAL, and only then may the caller seal the file. A failure before the
seal leaves the file plain. After a crash between the append and the delete, the
next run finds the rows in the record and only deletes them. A crash after the delete leaves the
rows in the record, so nothing is lost.

This is a storage step, not a graph decision: the same rows go into the record
of the file that they came from, so no admission is opened. The record line
keeps the time, the file path, the row count of each table and the SHA-256 of
the sealed bytes in plain form; the rows themselves are one sealed field.
:func:`read_records` reads it with a passphrase, and :mod:`mind_mem.sealed_graph_view` puts its rows back beside the
rows that stayed, for each door of the graph.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any

from .file_share import open_append, open_bytes, open_text
from .observability import get_logger

_log = get_logger("sealed_graph_rows")

GRAPH_REL = os.path.join("memory", "knowledge_graph.db")
RECORD_REL = os.path.join("memory", "graph_sealed_rows.jsonl")
#: Every file whose lines hold a sealed field. A passphrase rotation re-seals
#: each of them, and refuses a workspace that holds a sealed line elsewhere.
SEALED_LINE_FILES = (RECORD_REL,)

#: The tables whose rows carry a ``source_block_id``.
_SOURCE_TABLES = ("edges", "edge_proposals")
#: The columns of each table that stays whose values name an entity.
_NAMING_COLUMNS = {
    "edges": ("subject", "object"),
    "edge_proposals": ("subject", "object"),
    "entity_merge_proposals": ("winner_id", "loser_id"),
    "entity_merge_lineage": ("winner_id", "loser_id"),
}


class SealedRecordError(RuntimeError):
    """The sealed graph record cannot be opened; the message names the cause."""


def _names_block(source: Any, ids: set[str]) -> bool:
    if not isinstance(source, str):
        return False
    return source in ids or source.split("::", 1)[0] in ids


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _rows(conn: sqlite3.Connection, table: str) -> list[tuple[int, dict[str, Any]]]:
    cur = conn.execute(f'SELECT rowid, * FROM "{table}"')  # nosec B608 - a name from _tables()
    cols = [d[0] for d in cur.description][1:]
    return [(int(r[0]), dict(zip(cols, r[1:]))) for r in cur.fetchall()]


def _canonical(text: Any) -> str:
    from .knowledge_graph import _canonicalise

    return _canonicalise(str(text))


def _entity_ids(conn: sqlite3.Connection, surfaces: set[str]) -> set[str]:
    """The entity id of each surface a staged proposal names, by the registry's read-only lookup."""
    import threading

    from .knowledge_graph import EntityRegistry

    conn.row_factory = sqlite3.Row
    try:
        registry = EntityRegistry(conn, threading.RLock())
        return {eid for surface in surfaces if (eid := registry.lookup(surface)) is not None}
    finally:
        conn.row_factory = None


def _collect(conn: sqlite3.Connection, ids: set[str]) -> dict[str, list[tuple[int, dict[str, Any]]]]:
    """The rows that move, by table, each with its rowid."""
    present = _tables(conn)
    moved: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    stay_names: set[str] = set()
    for table in _SOURCE_TABLES:
        if table not in present:
            continue
        for rowid, row in _rows(conn, table):
            if _names_block(row.get("source_block_id"), ids):
                moved.setdefault(table, []).append((rowid, row))
            else:
                for col in _NAMING_COLUMNS[table]:
                    stay_names.add(str(row.get(col)))
                    if table == "edge_proposals":
                        stay_names.add(_canonical(row.get(col)))
    for table in ("entity_merge_proposals", "entity_merge_lineage"):
        if table in present:
            for _rowid, row in _rows(conn, table):
                stay_names.update(str(row.get(col)) for col in _NAMING_COLUMNS[table])
    named = {str(row.get(col)) for _rid, row in moved.get("edges", []) for col in ("subject", "object")}
    if "aliases" in present:
        stay_names |= _entity_ids(conn, set(stay_names))
        proposed = {str(row.get(col)) for _rid, row in moved.get("edge_proposals", []) for col in ("subject", "object")}
        named |= _entity_ids(conn, proposed)
    orphans = named - stay_names
    if orphans and "entities" in present:
        ents = [(rid, row) for rid, row in _rows(conn, "entities") if str(row.get("id")) in orphans]
        if ents:
            moved["entities"] = ents
        if "aliases" in present:
            alias_rows = [(rid, row) for rid, row in _rows(conn, "aliases") if str(row.get("entity_id")) in orphans]
            if alias_rows:
                moved["aliases"] = alias_rows
    return moved


def _counts(moved: dict[str, list[Any]]) -> dict[str, int]:
    return {table: len(rows) for table, rows in sorted(moved.items())}


def _refuse_outgoing_key(em: Any) -> None:
    """Raise when *em* does not hold the workspace's key now: its salt or its check value is not the workspace's.

    A workspace with no check value yet is judged as the seal path judges it: by a sealed file that *em* must open.
    """
    from .key_check import WorkspaceKeyError, refuse

    try:
        refuse(em)
    except WorkspaceKeyError as exc:
        raise SealedRecordError(str(exc)) from exc


def _append(workspace: str, record_rel: str, rel: str, moved: dict[str, list[tuple[int, dict[str, Any]]]], em: Any) -> None:
    """Append one line that holds the moved rows sealed to *record_rel*, flush it, and read it back.

    The rows are sealed under the file's lock, which a passphrase rotation holds
    from its first read to its last swap. *em* seals with the key it holds, so
    under that lock its salt and its key check value must be the workspace's
    now: any other manager is refused, and nothing is written. A file that ends
    in the middle of a line (an append that stopped) gets a line break first, so
    the new line is whole. Only a line that reads back byte-equal and opens to the
    rows returns, and only then may the caller delete the rows from the graph.
    """
    from .mind_filelock import FileLock

    if record_rel not in SEALED_LINE_FILES:
        raise ValueError(f"{record_rel!r} is not a file of sealed lines")
    plain = {table: [row for _rid, row in rows] for table, rows in sorted(moved.items())}
    path = os.path.join(os.path.abspath(workspace), record_rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with FileLock(path):
        _refuse_outgoing_key(em)
        payload = json.dumps(plain, sort_keys=True, ensure_ascii=False).encode("utf-8")
        sealed = em.encrypt(payload)
        line = {
            "time": datetime.now(timezone.utc).isoformat(),
            "file": rel,
            "counts": _counts(moved),
            "sha256": hashlib.sha256(sealed).hexdigest(),
            "rows": base64.b64encode(sealed).decode("ascii"),
        }
        text = (json.dumps(line, sort_keys=True) + "\n").encode("utf-8")
        with open_append(path) as fh:  # the rotation replaces this file: each open waits out a replace
            if fh.tell() and _ends_mid_line(path):
                fh.write(b"\n")
            at = fh.tell()
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        with open_bytes(path) as fh:
            fh.seek(at)
            back = fh.read(len(text) + 1)
        if back != text or em.decrypt(base64.b64decode(json.loads(back)["rows"])) != payload:
            raise SealedRecordError(f"the line appended to {record_rel} did not read back as written: the graph rows stay")


def _ends_mid_line(path: str) -> bool:
    """True when the last byte of *path* is not a line break: the append before this one stopped part way."""
    with open_bytes(path) as fh:
        fh.seek(-1, os.SEEK_END)
        return fh.read(1) != b"\n"


def _delete_rows(conn: sqlite3.Connection, moved: dict[str, list[tuple[int, dict[str, Any]]]]) -> None:
    """Delete the moved rows in one transaction (the one graph delete outside a merge reversal)."""
    statements = {
        "edges": "DELETE FROM edges WHERE rowid = ?",
        "edge_proposals": "DELETE FROM edge_proposals WHERE rowid = ?",
        "aliases": "DELETE FROM aliases WHERE rowid = ?",
        "entities": "DELETE FROM entities WHERE rowid = ?",
    }
    with conn:
        for table in ("edges", "edge_proposals", "aliases", "entities"):
            conn.executemany(statements[table], [(rid,) for rid, _row in moved.get(table, [])])


def _drop_freed(conn: sqlite3.Connection) -> None:
    """Drop the bytes that the deleted rows left in free pages and in the WAL."""
    conn.execute("VACUUM")
    if (conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() or (0,))[0]:  # busy: a reader keeps the old pages
        raise RuntimeError("the knowledge graph is open in another process, so freed graph bytes stay in its log: run it again")


def move_graph_rows(workspace: str, rel: str, ids: list[str], em: Any) -> dict[str, int]:
    """Move the graph rows of the blocks *ids* of *rel* into the sealed record; return the counts.

    A workspace with no graph file opens none and makes none. Any failure
    raises, so the caller leaves the file plain.
    """
    path = os.path.join(os.path.abspath(workspace), GRAPH_REL)
    if not ids or not os.path.isfile(path):
        return {}
    conn = sqlite3.connect(path, timeout=30.0)
    try:
        conn.execute("PRAGMA secure_delete = ON")  # a deleted row's bytes are zeroed in its page
        moved = _collect(conn, set(ids))
        if not moved:
            return {}
        from .sealed_graph_view import not_in_the_record

        if new := not_in_the_record(workspace, moved, em):  # a row that a door changed in the record is newer than this one
            _append(workspace, RECORD_REL, rel, new, em)
        _delete_rows(conn, moved)
        _drop_freed(conn)
    finally:
        conn.close()
    counts = _counts(moved)
    _log.info("graph_rows_sealed", path=rel, counts=counts)
    return counts


def append_rows(workspace: str, rel: str, rows: dict[str, list[dict[str, Any]]], em: Any) -> None:
    """Append one line with *rows*, that a door of the graph wrote and that hold text of a sealed file, sealed with *em*."""
    _append(workspace, RECORD_REL, rel, {table: [(0, row) for row in kept] for table, kept in rows.items()}, em)


def read_records(workspace: str, passphrase: str | None, *, broken: list[int] | None = None) -> list[dict[str, Any]]:
    """Each whole line of the sealed record with its rows opened: ``time``, ``file``, ``counts``, ``rows``.

    A line that does not parse (an append that stopped part way, later or last) is left out and its number goes to
    *broken* and to the log. With no passphrase, a wrong one, or a line whose digest does not match, it raises
    :class:`SealedRecordError` with the cause. It writes nothing.
    """
    root = os.path.abspath(workspace)
    path = os.path.join(root, RECORD_REL)
    if not os.path.isfile(path):
        return []
    if not passphrase:
        raise SealedRecordError("the sealed graph record needs a passphrase (MIND_MEM_ENCRYPTION_PASSPHRASE)")
    if not os.path.isfile(os.path.join(root, ".mind-mem-keys", "salt")):
        raise SealedRecordError("the workspace has no key material for the sealed graph record")
    from .encryption import EncryptionManager

    em = EncryptionManager(root, passphrase)
    out = []
    with open_text(path) as fh:
        lines = fh.readlines()
    for n, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        entry = open_line(n, raw, em)
        if entry is not None:
            out.append(entry)
        elif broken is not None:
            broken.append(n)
    return out


def open_line(n: int, raw: str | bytes, em: Any) -> dict[str, Any] | None:
    """Line *n* of the record with its rows opened by *em*, or None for a line that an append left part way (logged).

    Raises:
        SealedRecordError: a whole line whose digest does not match, or that *em* does not open.
    """
    try:
        line = json.loads(raw)
        sealed = base64.b64decode(line["rows"], validate=True)
    except (ValueError, KeyError, TypeError):
        _log.warning("sealed_record_line_broken", line=n)  # an append that stopped: the line holds no whole entry
        return None
    if hashlib.sha256(sealed).hexdigest() != line.get("sha256"):
        raise SealedRecordError(f"line {n} of the sealed graph record does not match its digest")
    try:
        rows = json.loads(em.decrypt(sealed).decode("utf-8"))
    except ValueError as exc:
        raise SealedRecordError(f"line {n} of the sealed graph record does not open with this passphrase") from exc
    return {"time": line.get("time"), "file": line.get("file"), "counts": line.get("counts"), "rows": rows}


def sealed_entry(raw: bytes) -> bytes | None:
    """The sealed bytes of one line of a file of sealed lines, or None when the line holds none."""
    from .encryption import has_magic

    if b'"rows"' not in raw:
        return None
    try:
        line = json.loads(raw)
        sealed = base64.b64decode(line["rows"], validate=True) if isinstance(line, dict) else b""
    except (ValueError, KeyError, TypeError):
        return None
    return sealed if has_magic(sealed) else None


def reseal_lines(data: bytes, label: str, open_old: Any, open_new: Any, seal_new: Any) -> tuple[bytes, int]:
    """*data* with each sealed field under the incoming key; return it and the count re-sealed.

    *open_old* and *open_new* return the plaintext of sealed bytes under the
    outgoing or the incoming key, or None; *seal_new* seals under the incoming
    key. A field under the outgoing key is re-sealed and its digest recomputed;
    a field already under the incoming key, a blank line and a torn last line
    (no line break) are kept byte-equal. A whole line that does not parse to a
    sealed field, that opens under neither key, or whose digest does not match,
    raises naming *label* and the line number, so the caller writes nothing. No
    key is derived here.
    """
    lines = data.splitlines(keepends=True)
    out, resealed = [], 0
    for n, raw in enumerate(lines, start=1):
        sealed = sealed_entry(raw)  # None for a blank line and for a line that does not parse
        if sealed is None:
            if raw.strip() and raw.endswith(b"\n"):
                raise SealedRecordError(f"line {n} of {label} is damaged: it is whole and holds no sealed field")
            out.append(raw)
            continue
        line = json.loads(raw)
        if hashlib.sha256(sealed).hexdigest() != line.get("sha256"):
            raise SealedRecordError(f"line {n} of {label} does not match its digest")
        if open_new(sealed) is not None:
            out.append(raw)
            continue
        plain = open_old(sealed)
        if plain is None:
            raise SealedRecordError(f"line {n} of {label} opens under neither the outgoing nor the incoming key")
        fresh = seal_new(plain)
        text = raw.decode("utf-8")
        for key, old, new in (
            ("rows", line["rows"], base64.b64encode(fresh).decode("ascii")),
            ("sha256", line["sha256"], hashlib.sha256(fresh).hexdigest()),
        ):
            field = json.dumps(key) + ": " + json.dumps(old)
            if text.count(field) != 1:
                raise SealedRecordError(f"line {n} of {label} has no single {key} field to re-seal")
            text = text.replace(field, json.dumps(key) + ": " + json.dumps(new))
        out.append(text.encode("utf-8"))
        resealed += 1
    return b"".join(out), resealed


__all__ = [
    "GRAPH_REL",
    "RECORD_REL",
    "SEALED_LINE_FILES",
    "SealedRecordError",
    "append_rows",
    "move_graph_rows",
    "open_line",
    "read_records",
    "reseal_lines",
    "sealed_entry",
]

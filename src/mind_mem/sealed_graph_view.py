# Copyright 2026 STARGA, Inc.
"""The knowledge graph with the rows of its sealed record: what each door of the graph opens.

Before a corpus file is sealed, the graph rows that its blocks made move to a sealed record
(:mod:`mind_mem.sealed_graph_rows`). A door that opens the graph file alone would answer as if these rows were gone.

* :func:`open_graph` gives the graph for a read. With no record it is the graph file. With one it is a copy in memory that
  holds the rows of both. No key for the record is a refusal, never a smaller answer.
* :func:`write_graph` gives the graph for a write. A row whose source block is in a sealed file, or that names an entity
  of the record, holds text of a sealed file: it goes to the record. Every other row goes to the graph file, as before.

A row that is in both places counts once, as :func:`_newer` says. A write to the record holds the rotation lock of the
workspace from its read to its append, and a write that is refused leaves nothing.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from typing import Any

from . import key_check
from .file_share import open_bytes
from .knowledge_graph import PROPOSAL_STAGED, EntityRegistry, KnowledgeGraph, _canonicalise, default_db_path
from .sealed_graph_rows import GRAPH_REL, RECORD_REL, SealedRecordError, append_rows, open_line
from .sealed_index import is_sealed
from .sealed_place import DIGEST, holds_sealed, key_of, text_files

__all__ = [
    "SealedGraph",
    "default_db_path",
    "evidence_name",
    "exported_edges",
    "has_record",
    "not_in_the_record",
    "open_graph",
    "write_graph",
]

#: The columns that name one row, for each table of the graph.
_KEYS = {
    "entities": ("id",),
    "aliases": ("alias",),
    "edges": ("subject", "predicate", "object", "source_block_id"),
    "edge_proposals": ("proposal_id",),
    "entity_merge_proposals": ("proposal_id",),
    "entity_merge_lineage": ("proposal_id",),
}
#: The name in a record line for the rows that a merge reversal took out: each one is ``{"table": ..., "key": [...]}``.
_GONE = "gone"

_Rows = dict[str, dict[tuple[Any, ...], dict[str, Any]]]


def _workspace_of(db_path: str) -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(db_path)))


def _record(workspace: str) -> str:
    return os.path.join(workspace, RECORD_REL)


def has_record(db_path: str) -> bool:
    """True when the graph of *db_path* has a sealed record beside it."""
    return os.path.isfile(_record(_workspace_of(db_path)))


def _lines(workspace: str, key: Any) -> list[dict[str, Any]]:
    """The opened rows of each line of the record. The key keeps them, and only the lines after the last read are opened."""
    path = _record(workspace)
    if not os.path.isfile(path):
        return []
    with open_bytes(path) as handle:
        now = os.fstat(handle.fileno())
        name = (os.path.realpath(path), now.st_dev, now.st_ino)
        kept: dict[str, Any] = key.__dict__.setdefault("_graph_record", {})
        if kept.get("name") != name or kept["end"] > now.st_size:  # another file: a rotation replaced it
            kept.update(name=name, end=0, count=0, lines=[])
        handle.seek(kept["end"])
        for raw in handle:
            if not raw.endswith(b"\n"):
                break  # an append that goes on or stopped: its rows are still in the graph file
            if raw.strip() and (entry := open_line(kept["count"] + 1, raw, key)) is not None:
                kept["lines"].append(entry["rows"])
            kept["end"] += len(raw)
            kept["count"] += 1
    return list(kept["lines"])


def _held(workspace: str, key: Any) -> tuple[_Rows, set[tuple[str, tuple[Any, ...]]]]:
    """The rows of the record, a later line over an earlier one, and the rows that a later line took out."""
    rows: _Rows = {table: {} for table in _KEYS}
    gone: set[tuple[str, tuple[Any, ...]]] = set()
    for line in _lines(workspace, key):
        for table, columns in _KEYS.items():
            for row in line.get(table, ()):
                name = tuple(row[column] for column in columns)
                rows[table][name] = row
                gone.discard((table, name))
        for entry in line.get(_GONE, ()):
            table, name = str(entry["table"]), tuple(entry["key"])
            rows[table].pop(name, None)
            gone.add((table, name))
    return rows, gone


def _newer(table: str, plain: dict[str, Any] | None, held: dict[str, Any]) -> dict[str, Any]:
    """The row that counts when the graph file and the record both have it: the one of the record, with two exceptions.

    A decided proposal counts before a staged one, and an entity keeps the observations of both.
    """
    if plain is None:
        return held
    if table == "edge_proposals" and held["status"] == PROPOSAL_STAGED != plain["status"]:
        return plain
    if table == "entities" and plain.get("observations", "[]") != held.get("observations", "[]"):
        both = {fact for row in (plain, held) for fact in json.loads(row.get("observations") or "[]")}
        return {**plain, **held, "observations": json.dumps(sorted(both), separators=(",", ":"), ensure_ascii=False)}
    return {**plain, **held}


def not_in_the_record(workspace: str, moved: dict[str, list[tuple[int, dict[str, Any]]]], key: Any) -> dict[str, Any]:
    """The rows of *moved*, by table, that say something the record does not say yet: the ones to append to it."""
    held, gone = _held(workspace, key)
    out: dict[str, Any] = {}
    for table, rows in moved.items():
        for rowid, row in rows:
            name = tuple(row[column] for column in _KEYS[table])
            known = held[table].get(name)
            if (table, name) not in gone and (known is None or (row := _newer(table, row, known)) != {**row, **known}):
                out.setdefault(table, []).append((rowid, row))
    return out


def _read(conn: sqlite3.Connection) -> _Rows:
    """Each row of each graph table of *conn*, by its key."""
    out: _Rows = {}
    present = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    for table, columns in _KEYS.items():
        out[table] = {}
        if table in present:
            cursor = conn.execute(f"SELECT * FROM {table}")  # nosec B608 - a name of _KEYS
            names = [column[0] for column in cursor.description]
            for values in cursor.fetchall():
                row = dict(zip(names, tuple(values)))
                out[table][tuple(row[column] for column in columns)] = row
    return out


class _Registry(EntityRegistry):
    """The entity registry of a :class:`SealedGraph`: an observation that it adds goes to the record."""

    graph: SealedGraph

    def add_observation(self, surface: str, fact: str) -> list[str]:
        with self.graph.writing():
            return super().add_observation(surface, fact)


class SealedGraph(KnowledgeGraph):
    """The graph file and its sealed record as one graph, in memory. What a call writes goes to the record."""

    def __init__(self, workspace: str, key: Any) -> None:
        self._root, self._key = workspace, key
        self._db_path = os.path.realpath(os.path.join(workspace, GRAPH_REL))
        self._lock = threading.RLock()
        self._ontology_mode, self._ontology = "off", None
        self._depth = 0
        self._load()

    def _stamp(self) -> tuple[int, int, int]:
        try:
            now = os.stat(_record(self._root))
        except FileNotFoundError:
            return (0, 0, 0)
        return (now.st_ino, now.st_size, now.st_mtime_ns)

    def _load(self) -> None:
        """Fill a new copy in memory from both places."""
        self._stamped = self._stamp()
        self.held, gone = _held(self._root, self._key)
        rows: _Rows = {table: {} for table in _KEYS}
        if os.path.isfile(self._db_path):
            with contextlib.closing(KnowledgeGraph.open_read_only(self._db_path)) as plain:
                rows = _read(plain._conn)
        for table, held in self.held.items():
            for name, row in held.items():
                rows[table][name] = _newer(table, rows[table].get(name), row)
        for table, name in gone:
            rows[table].pop(name, None)
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(self.SCHEMA)
        self.entities = _Registry(self._conn, self._lock)
        self.entities.graph = self
        if any("observations" in row for row in rows["entities"].values()):
            self.entities.migrate_observations()
        if any("entity_type" in row for row in rows["entities"].values()):
            self.entities.migrate_entity_type()
        for table in ("entities", "aliases", "edges", "edge_proposals", "entity_merge_proposals", "entity_merge_lineage"):
            known = [str(column[1]) for column in self._conn.execute(f"PRAGMA table_info({table})")]
            for row in rows[table].values():
                columns = [column for column in known if row.get(column) is not None]
                marks = ", ".join("?" * len(columns))
                self._conn.execute(  # the names are those of the schema of this class
                    f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({marks})",  # nosec B608
                    [row[column] for column in columns],
                )
        self._conn.commit()
        self._seen = _read(self._conn)

    def names(self, surface: str) -> bool:
        """True when *surface* is the name of an entity of the record."""
        name = _canonicalise(surface)
        return (name,) in self.held["aliases"] or (name,) in self.held["entities"] or (surface,) in self.held["entities"]

    @contextlib.contextmanager
    def writing(self) -> Iterator[None]:
        """Read again what another process added, run the call, then append what it changed. A call that fails leaves nothing."""
        if self._depth:
            yield  # a call inside a call: the outer one appends
            return
        refusal = "a passphrase rotation of this workspace is still running: try again later; nothing was written"
        with key_check.rotation_lock(self._key._keys_dir, refusal):
            if self._stamped != self._stamp():
                self._load()
            self._depth += 1
            try:
                yield
            except BaseException:
                self._load()
                raise
            finally:
                self._depth -= 1
            self._append()

    def _append(self) -> None:
        now = _read(self._conn)
        rows = {t: [row for name, row in now[t].items() if self._seen[t].get(name) != row] for t in _KEYS}
        rows[_GONE] = [{"table": t, "key": list(name)} for t in _KEYS for name in self._seen[t] if name not in now[t]]
        if not any(rows.values()):
            return
        if not os.path.isfile(self._db_path):
            KnowledgeGraph(self._db_path).close()  # a door reads "no graph file" as "no graph"
        append_rows(self._root, GRAPH_REL.replace(os.sep, "/"), {table: kept for table, kept in rows.items() if kept}, self._key)
        self._seen, self._stamped = now, self._stamp()

    def close(self) -> None:
        """Append what a helper wrote to the copy with no call of this class, then close the copy."""
        try:
            if _read(self._conn) != self._seen:
                with key_check.rotation_lock(self._key._keys_dir):
                    self._append()
        finally:
            super().close()

    def add_edge(self, *args: Any, **kwargs: Any) -> Any:
        with self.writing():
            return super().add_edge(*args, **kwargs)

    def propose_edge_ex(self, *args: Any, **kwargs: Any) -> Any:
        with self.writing():
            return super().propose_edge_ex(*args, **kwargs)

    def approve_edge(self, *args: Any, **kwargs: Any) -> Any:
        with self.writing():
            return super().approve_edge(*args, **kwargs)

    def reject_edge(self, *args: Any, **kwargs: Any) -> Any:
        with self.writing():
            return super().reject_edge(*args, **kwargs)

    def approve_entity_merge(self, *args: Any, **kwargs: Any) -> Any:
        with self.writing():
            return super().approve_entity_merge(*args, **kwargs)

    def reverse_entity_merge(self, *args: Any, **kwargs: Any) -> Any:
        with self.writing():
            return super().reverse_entity_merge(*args, **kwargs)


def _with_record(workspace: str) -> SealedGraph:
    try:
        return SealedGraph(workspace, key_of(workspace, None, _record(workspace)))
    except SealedRecordError as exc:  # the line is named, never its rows
        from .storage.refusal import StoreRefused

        raise StoreRefused(f"{exc}; the graph is not answered in part", cause="decrypt_failed", workspace=workspace) from exc


def open_graph(db_path: str, *, read_only: bool = False) -> KnowledgeGraph:
    """The graph of *db_path* for a read, with the rows of its sealed record.

    Raises:
        StoreRefused: there is a record, and the store of the workspace has no key for it.
    """
    workspace = _workspace_of(db_path)
    if os.path.isfile(_record(workspace)):
        return _with_record(workspace)
    return KnowledgeGraph.open_read_only(db_path) if read_only else KnowledgeGraph(db_path)


def evidence_name(graph: KnowledgeGraph, name: str) -> str:
    """The entity name *name* for a ledger that is not sealed: its digest when the row of *graph* goes to the record."""
    if not isinstance(graph, SealedGraph):
        return name
    from .recall_digests import query_hash

    return DIGEST + query_hash(name)


def exported_edges(db_path: str) -> tuple[list[dict[str, Any]], int]:
    """The edges for a file that leaves the workspace in the clear, and how many edges of sealed files are left out of it."""
    with contextlib.closing(open_graph(db_path)) as graph:
        held = graph.held["edges"] if isinstance(graph, SealedGraph) else {}
        rows = _read(graph._conn)["edges"]
    return [row for name, row in rows.items() if name not in held], len(rows.keys() & held.keys())


def write_graph(db_path: str, *, source: str = "", names: Iterable[str] = (), proposal: str = "", out_of: str = "") -> KnowledgeGraph:
    """The graph of *db_path* for one write: the record's when the row holds text of a sealed file, the graph file otherwise.

    *source* is the source block of the row, *names* the entities that it names, *proposal* the id of the proposal that the
    write decides, and *out_of* the corpus file that the row was read from.

    Raises:
        StoreRefused: a file is sealed, and the store of the workspace has no key to tell where the row goes.
    """
    workspace = _workspace_of(db_path)
    recorded = os.path.isfile(_record(workspace))
    if not recorded and not holds_sealed(workspace):
        return KnowledgeGraph(db_path)
    graph = _with_record(workspace) if recorded else KnowledgeGraph(db_path)
    try:
        if proposal:
            edge, merge = graph.get_edge_proposal(proposal), graph.get_entity_merge_proposal(proposal)
            source = source or (edge.source_block_id if edge else "")
            names = [*names, *((edge.subject, edge.object) if edge else ()), *((merge.winner_id, merge.loser_id) if merge else ())]
        held = isinstance(graph, SealedGraph) and (
            any((proposal,) in graph.held[table] for table in ("edge_proposals", "entity_merge_proposals"))
            or any(graph.names(name) for name in names)
        )
        sealed = held or (out_of and is_sealed(out_of)) or (source and _in_a_sealed_file(workspace, source))
    except BaseException:
        graph.close()
        raise
    if bool(sealed) == isinstance(graph, SealedGraph):
        return graph
    graph.close()
    return _with_record(workspace) if sealed else KnowledgeGraph(db_path)


def _in_a_sealed_file(workspace: str, source: str) -> bool:
    """True when the block that *source* names, or the block before its ``::``, is in a sealed file. Plain files come first."""
    from .storage.corpus_files import start_reader

    wanted = {source.strip(), source.strip().split("::", 1)[0]}
    read = start_reader(workspace)
    for path in sorted(text_files(workspace), key=is_sealed):
        if any(block.get("_id") in wanted for block in read(path)):
            return is_sealed(path)
    return False

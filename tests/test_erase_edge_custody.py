# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" fixture is the argument of each test)
"""A ``derived_from`` edge reaches the erase closure whatever kind its pair held first.

The edge table keeps one row per ``(src, dst)`` pair, and its ``kind`` is set
once. A ``derived_from`` call on a pair that already held another typed kind
used to leave no trace the closure could read, so an erase of the source left
that derived block served. A set-once ``derives`` custody column now records
the call, and the closure reads ``kind = 'derived_from' OR derives = 1``.

Fixture: a canary source S and six blocks, each with a canary and no
``DerivedFrom`` field, joined to S only by edges, in this order:

* X1: ``supports``, then ``derived_from`` (its row is 31 days old at the prune).
* X2: ``cites`` through the importer link path, then ``derived_from``.
* X3: ``derived_from``, then ``supports``.  X4: ``contradicts``, then ``derived_from``.
* X5: ``supports`` only.  X6: a ``derived_from`` row written before the column.

After an erase of S: X1, X2, X3, X4 and X6 are tombstoned and the authorisation
row names each with ``edge:derived_from``; no USER tool or resource serves their
canaries; X5 stays served; the X4 row keeps kind ``contradicts``.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from test_derivation_closure import _chain
from test_erase_reaches_derived_blocks import CALLERS, S, _engine_recall, _status, erase
from test_read_surface_acl_enumeration import _call, _read_resource, _tools, sweep
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

X1, X2, X3, X4, X5, X6 = (f"IMP-D6N-X{n}" for n in range(1, 7))
MARKERS = {f"zqN1X{n}": block for n, block in enumerate((X1, X2, X3, X4, X5, X6), start=1)} | {"zqN1SRC": S}
ERASED = (X1, X2, X3, X4, X6)
RESOURCES = ("mind-mem://decisions", "mind-mem://recall/frost%20telemetry%20rollout")


def _db(root: Path) -> str:
    return os.path.join(str(root), ".mind-mem-index", "recall.db")


def legacy_edge(root: Path, src: str, dst: str) -> None:
    """A ``derived_from`` row as a store written before the ``derives`` column holds it."""
    from mind_mem.retrieval_graph import ensure_graph_tables

    ensure_graph_tables(str(root))
    with sqlite3.connect(_db(root)) as con:
        columns = {row[1] for row in con.execute("PRAGMA table_info(co_retrieval)")}
        if "derives" in columns:  # the fixture's side stores migrated the table: return it to its pre-column form
            con.execute("ALTER TABLE co_retrieval DROP COLUMN derives")
        for name, ddl in (("kind", "TEXT NOT NULL DEFAULT 'cooccurrence'"), ("origin_project", "TEXT NOT NULL DEFAULT ''")):
            if name not in columns:
                con.execute(f"ALTER TABLE co_retrieval ADD COLUMN {name} {ddl}")
        con.execute(
            "INSERT INTO co_retrieval (mem1_id, mem2_id, weight, hit_count, updated_at, kind) VALUES (?, ?, 1.0, 1, datetime('now'), ?)",
            (src, dst, "derived_from"),
        )


def importer_cites(root: Path, monkeypatch: pytest.MonkeyPatch, src: str, dst: str) -> None:
    """A ``cites`` edge from *src* to *dst*, written by the importer's wikilink pass."""
    from mind_mem.importers import engine
    from mind_mem.importers.records import ImportRecord

    ids = {"x2.md": src, "source.md": dst}
    monkeypatch.setattr(engine, "block_id_for", lambda record: ids[record.external_id])
    records = (ImportRecord("notes", "x2.md", "summary", links=("source",)), ImportRecord("notes", "source.md", "source"))
    assert engine._materialize_link_edges(str(root), records) == 1


def _seed(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import retrieval_graph, sqlite_index
    from mind_mem.block_lineage import add_block_edge

    _w(root, "decisions/DECISIONS.md", _blk(S, "zqN1SRCcanary"))
    _w(root, "memory/IMPORTED.md", "".join(_blk(block, f"{marker}canary") for marker, block in MARKERS.items() if block != S))
    legacy_edge(root, X6, S)
    ws_path = str(root)
    for src, kinds in ((X1, ("supports", "derived_from")), (X3, ("derived_from", "supports")), (X4, ("contradicts", "derived_from"))):
        for kind in kinds:
            add_block_edge(ws_path, src, S, kind)
    importer_cites(root, monkeypatch, X2, S)
    add_block_edge(ws_path, X2, S, "derived_from")
    add_block_edge(ws_path, X5, S, "supports")
    with sqlite3.connect(_db(root)) as con:
        con.execute("UPDATE co_retrieval SET updated_at = datetime('now', '-31 days') WHERE mem1_id = ? AND mem2_id = ?", (X1, S))
    retrieval_graph._retention_counter = 99  # the next logged recall runs the 30-day retention prune
    retrieval_graph.log_retrieval(ws_path, "prune probe", [{"_id": X5, "score": 1.0}])
    sqlite_index.build_index(ws_path)


@pytest.fixture
def custody(ws: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _seed(ws, monkeypatch)
    return ws


def served(root: Path, who: str | None) -> set[str]:
    """Every marker a USER tool, resource, id lookup or include_pending recall serves to *who*."""
    get_block = _tools()["get_block"]
    bodies = [_engine_recall(root, who), *(_call(get_block, root, who, block_id=block) for block in MARKERS.values())]
    bodies += [body for responses in sweep(root, who).values() for body in responses]
    bodies += [_read_resource(root, who, uri) for uri in RESOURCES]
    return {marker for marker in MARKERS if any(marker in body for body in bodies)}


def _kinds(root: Path) -> dict[str, str]:
    with sqlite3.connect(_db(root)) as con:
        return {src: kind for src, kind in con.execute("SELECT mem1_id, kind FROM co_retrieval WHERE mem2_id = ?", (S,))}


def _admitted(root: Path) -> dict[str, Any]:
    return [row["metadata"] for row in _chain(str(root)) if row["metadata"].get("delete_phase") == "admitted"][-1]


# --- the oracle -------------------------------------------------------------------


def test_every_canary_is_served_before_the_erase_and_the_old_typed_row_survives_the_prune(custody: Path) -> None:
    kinds = _kinds(custody)
    assert kinds[X1] == "supports", "the 31-day-old typed X1 row must survive the 100th-call retention prune"
    assert {kinds[X2], kinds[X3], kinds[X4], kinds[X5], kinds[X6]} == {"cites", "derived_from", "contradicts", "supports"}
    for who in CALLERS:
        assert served(custody, who) == set(MARKERS), f"positive control failed for {who!r}"


def test_an_erase_reaches_every_derived_from_edge_whatever_kind_its_row_holds(custody: Path) -> None:
    reply = erase(custody)
    assert '"status": "deleted"' in reply, reply
    assert {block: _status(custody, block) for block in ERASED} == dict.fromkeys(ERASED, "tombstoned")
    assert _status(custody, X5) == "active", "a supports-only edge is not a derivation"
    relations = _admitted(custody)["closure_relations"]
    assert {block: relations.get(block) for block in ERASED} == dict.fromkeys(ERASED, "edge:derived_from"), relations
    assert X5 not in relations
    assert _kinds(custody)[X4] == "contradicts", "the custody column must not overwrite the first kind"
    for who in CALLERS:
        assert served(custody, who) == {"zqN1X5"}, f"{who!r} was served erased text"


# --- the writer ---------------------------------------------------------------------


def _derives(root: Path) -> dict[str, int]:
    with sqlite3.connect(_db(root)) as con:
        return {src: int(flag) for src, flag in con.execute("SELECT mem1_id, derives FROM co_retrieval WHERE mem2_id = ?", (S,))}


def test_the_custody_column_is_set_once_and_never_cleared(custody: Path) -> None:
    from mind_mem.block_lineage import add_block_edge

    assert _derives(custody) == {X1: 1, X2: 1, X3: 1, X4: 1, X5: 0, X6: 0}
    for kind in ("supports", "cites", "contradicts"):
        add_block_edge(str(custody), X3, S, kind)
    assert _derives(custody)[X3] == 1, "a later kind cleared the custody flag"


def test_a_store_with_no_custody_column_still_reaches_a_derived_from_row(ws: Path) -> None:
    from mind_mem import sqlite_index

    _w(ws, "decisions/DECISIONS.md", _blk(S, "zqN1SRCcanary"))
    _w(ws, "memory/IMPORTED.md", _blk(X6, "zqN1X6canary"))
    legacy_edge(ws, X6, S)
    sqlite_index.build_index(str(ws))
    with sqlite3.connect(_db(ws)) as con:
        assert "derives" not in {row[1] for row in con.execute("PRAGMA table_info(co_retrieval)")}
    assert '"status": "deleted"' in erase(ws)
    assert _status(ws, X6) == "tombstoned"
    assert _admitted(ws)["closure_relations"] == {X6: "edge:derived_from"}

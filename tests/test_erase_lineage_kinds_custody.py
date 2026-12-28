# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" fixture is the argument of each test)
"""A ``derived_from`` kind kept only in ``lineage_kinds`` reaches the erase closure.

``co_retrieval`` keeps one row per pair, and its ``kind`` is the first explicit
kind. The ``derives`` custody flag records a ``derived_from`` call made since that
column exists. A call made before it, on a pair that held ``supports`` or
``cites`` first, left the row at its first kind with ``derives = 0``; the
``lineage_kinds`` table (written by ``record_kind`` for every explicit kind) still
holds the derivation. The closure reads that table too.

Fixture: a source S and three blocks joined to it only by edges:

* L1: ``supports``, then ``derived_from``, row migrated with ``derives = 0``.
* L2: ``cites``, then ``derived_from``, on a store with no ``derives`` column.
* L3: ``supports`` only (control: not a derivation).
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from test_derivation_closure import _chain
from test_erase_reaches_derived_blocks import S, _status, erase
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

L1, L2, L3 = "IMP-D6K-L1", "IMP-D6K-L2", "IMP-D6K-L3"


def _db(root: Path) -> str:
    return os.path.join(str(root), ".mind-mem-index", "recall.db")


def _seed(root: Path, *, drop_custody_column: bool) -> None:
    from mind_mem import sqlite_index
    from mind_mem.block_lineage import add_block_edge

    _w(root, "decisions/DECISIONS.md", _blk(S, "zqL1SRCcanary"))
    _w(root, "memory/IMPORTED.md", "".join(_blk(block, f"zq{block[-2:]}canary") for block in (L1, L2, L3)))
    for src, kinds in ((L1, ("supports", "derived_from")), (L2, ("cites", "derived_from")), (L3, ("supports",))):
        for kind in kinds:
            add_block_edge(str(root), src, S, kind)
    with sqlite3.connect(_db(root)) as con:  # the state a derived_from call made before the custody column left
        con.execute("UPDATE co_retrieval SET derives = 0 WHERE mem2_id = ?", (S,))
        if drop_custody_column:
            con.execute("ALTER TABLE co_retrieval DROP COLUMN derives")
    sqlite_index.build_index(str(root))


def _tables(root: Path) -> tuple[dict[str, str], set[tuple[str, str]]]:
    with sqlite3.connect(_db(root)) as con:
        rows = {src: kind for src, kind in con.execute("SELECT mem1_id, kind FROM co_retrieval WHERE mem2_id = ?", (S,))}
        kinds = {(src, kind) for src, kind in con.execute("SELECT mem1_id, kind FROM lineage_kinds WHERE mem2_id = ?", (S,))}
    return rows, kinds


def _check(root: Path) -> None:
    rows, kinds = _tables(root)
    assert rows == {L1: "supports", L2: "cites", L3: "supports"}, f"positive control: the rows keep the first kind ({rows})"
    assert {(L1, "derived_from"), (L2, "derived_from")} <= kinds and (L3, "derived_from") not in kinds, kinds
    assert '"status": "deleted"' in erase(root)
    assert {block: _status(root, block) for block in (L1, L2, L3)} == {L1: "tombstoned", L2: "tombstoned", L3: "active"}
    admitted = [row["metadata"] for row in _chain(str(root)) if row["metadata"].get("delete_phase") == "admitted"][-1]
    assert admitted["closure_relations"] == {L1: "edge:derived_from", L2: "edge:derived_from"}, admitted


def test_a_derivation_kept_only_in_lineage_kinds_is_tombstoned(ws: Path) -> None:
    _seed(ws, drop_custody_column=False)
    _check(ws)


def test_a_store_without_the_custody_column_reads_lineage_kinds(ws: Path) -> None:
    _seed(ws, drop_custody_column=True)
    with sqlite3.connect(_db(ws)) as con:
        assert "derives" not in {row[1] for row in con.execute("PRAGMA table_info(co_retrieval)")}
    _check(ws)

# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" fixture is the argument of each test)
"""Every derived_from read of the erase closure points from the derived block to its source.

A ``derived_from`` link D -> S means D was made from S. Erasing S must reach D.
Erasing D must never reach S: a closure read the wrong way round tombstones the
source of every derived block it erases.

The link is kept in four places, and each one is read by its own query:

* ``field``: the ``DerivedFrom`` field of D.
* ``row``: the ``kind`` of the ``co_retrieval`` row (lineage_kinds and ``derives`` cleared).
* ``kinds``: only ``lineage_kinds`` (the row holds ``supports`` and ``derives = 0``).
* ``derives``: only the set-once ``derives`` flag (the row holds ``supports``, lineage_kinds cleared).

Per place, the positive control shows that an erase of S reaches D through that
place alone, and the test shows that an erase of D leaves S active.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest
from test_erase_reaches_derived_blocks import S, _status, erase
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

D = "IMP-D6DIR-D1"

#: place -> the SQL that leaves the link only there (after ``add_block_edge``)
_ISOLATE = {
    "row": ("DELETE FROM lineage_kinds WHERE kind = 'derived_from'", "UPDATE co_retrieval SET derives = 0"),
    "kinds": ("UPDATE co_retrieval SET kind = 'supports', derives = 0",),
    "derives": ("UPDATE co_retrieval SET kind = 'supports'", "DELETE FROM lineage_kinds WHERE kind = 'derived_from'"),
}
PLACES = ("field", *_ISOLATE)


def _seed(root: Path, place: str) -> None:
    from mind_mem import sqlite_index
    from mind_mem.block_lineage import add_block_edge

    _w(root, "decisions/DECISIONS.md", _blk(S, "zqDIRSRCcanary"))
    _w(root, "memory/IMPORTED.md", _blk(D, "zqDIRDERcanary", extra=f"\nDerivedFrom: {S}" if place == "field" else ""))
    if place != "field":
        add_block_edge(str(root), D, S, "derived_from")
        with sqlite3.connect(os.path.join(str(root), ".mind-mem-index", "recall.db")) as con:
            for sql in _ISOLATE[place]:
                con.execute(sql)
    sqlite_index.build_index(str(root))


@pytest.mark.parametrize("place", PLACES)
def test_an_erase_of_the_source_reaches_the_derived_block_through_each_place(ws: Path, place: str) -> None:
    from mind_mem.derivation_closure import RELATION_EDGE, RELATION_FIELD, plan_delete

    _seed(ws, place)
    relation = RELATION_FIELD if place == "field" else RELATION_EDGE
    assert dict(plan_delete(str(ws), {S}).reached) == {D: relation}, f"positive control: {place} alone reaches D from S"
    assert dict(plan_delete(str(ws), {D}).reached) == {}, f"the {place} read points the wrong way: D reaches its source"


@pytest.mark.parametrize("place", PLACES)
def test_erasing_a_derived_block_leaves_its_source_active(ws: Path, place: str) -> None:
    _seed(ws, place)
    assert _status(ws, S) == "active" and _status(ws, D) == "active"
    assert '"status": "deleted"' in erase(ws, D)
    assert _status(ws, S) == "active", f"erasing the derived block tombstoned its source ({place})"

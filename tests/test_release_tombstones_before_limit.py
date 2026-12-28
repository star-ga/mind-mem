# Copyright 2026 STARGA, Inc.
"""Tombstones never take a place in the fetch window of released withheld rows.

A release decision admits withheld ids with no reindex, through
``blocks_fts_withheld``. That fetch is cut at ``max(retrieve_wide_k, limit)``
rows. When tombstones were dropped only after the cut, a release that named
both tombstoned ids and a still-releasable pending id let the tombstones
fill the whole window and the pending match was never fetched.

Fixture: 201 tombstoned blocks that match the query strongly, one pending
block that matches it weakly, and an active release decision that names all
202 ids. The default window (200) must return the pending block and no
tombstone; the positive control widens the window and shows the pending row
was in the index all along.
"""

from __future__ import annotations

import os
from pathlib import Path

from mind_mem.block_store import _render_block
from mind_mem.init_workspace import init
from mind_mem.sqlite_index import build_index, query_index

TERM = "zqtombwindow"
PENDING = "INBOX-20260101-900"
TOMBSTONES = tuple(f"INBOX-20260101-{n:03d}" for n in range(1, 202))


def _inbox_block(block_id: str, status: str, text: str) -> str:
    return _render_block({"_id": block_id, "Statement": text, "Date": "2026-01-01", "Status": status, "Type": "inbox"})


def _workspace(tmp_path: Path) -> str:
    ws = str(tmp_path / "release")
    os.makedirs(ws)
    init(ws)
    strong = f"{TERM} {TERM} {TERM} {TERM}"
    blocks = [_inbox_block(bid, "tombstoned", f"{strong} erased summary") for bid in TOMBSTONES]
    blocks.append(_inbox_block(PENDING, "pending", f"{TERM} and a long tail of other words about unrelated routes"))
    (Path(ws) / "memory" / "INBOX.md").write_text("\n".join(blocks), encoding="utf-8")
    build_index(ws, incremental=False)
    release = {"_id": "D-20260102-001", "Statement": "Release approved.", "Date": "2026-01-02", "Status": "active", "Type": "decision"}
    release["Releases"] = [*TOMBSTONES, PENDING]
    (Path(ws) / "decisions" / "DECISIONS.md").write_text(_render_block(release), encoding="utf-8")  # no reindex
    return ws


def _ids(ws: str, **kw: int) -> list[str]:
    return [hit["_id"] for hit in query_index(ws, TERM, limit=10, rerank=False, **kw)]


def test_tombstones_do_not_crowd_a_released_pending_match_out_of_the_window(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    wide = _ids(ws, retrieve_wide_k=len(TOMBSTONES) + 1)
    assert wide == [PENDING], f"positive control: the released pending row is indexed and matches ({wide})"
    assert _ids(ws) == [PENDING], "tombstones filled the default fetch window and hid a released pending match"


def test_a_released_tombstone_is_never_served(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    assert not set(_ids(ws, retrieve_wide_k=500)) & set(TOMBSTONES), "a release readmitted an erase's tombstone"

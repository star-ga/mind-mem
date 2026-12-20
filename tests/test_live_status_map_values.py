# Copyright 2026 STARGA, Inc.
"""The live-status map of a stale index gives each block the status its file holds now.

When the index is older than a corpus file, ``live_statuses`` reads the file
again and maps each block id to its status. A text status is kept as written,
so the ``include_pending`` widening still serves an unreleased ``pending``
block and an ``active`` block stays ``active``. A status that holds the
tombstone word becomes the plain tombstone, also when it is the first block
the map reads. Each block of the file gets its own entry, in any order.
"""

from __future__ import annotations

import os
from pathlib import Path

from mind_mem.admissibility import admit_leg, live_statuses, with_live_statuses
from mind_mem.init_workspace import init

A = "INBOX-20260101-001"
B = "INBOX-20260101-002"


def _block(bid: str, statement: str, status_lines: str) -> str:
    return f"[{bid}]\nStatement: {statement}\n{status_lines}\n"


def _stale(tmp_path: Path, first: str, second: str) -> str:
    """An index built over two inbox blocks, then the file written again with *first* and *second* status lines."""
    from mind_mem.sqlite_index import build_index, is_stale

    ws = str(tmp_path / "w")
    os.makedirs(ws)
    init(ws)
    inbox = Path(ws, "memory", "INBOX.md")
    inbox.write_text(_block(A, "a", "Status: active") + "\n" + _block(B, "b", "Status: active"), encoding="utf-8")
    build_index(ws, incremental=False)
    inbox.write_text(_block(A, "a changed", first) + "\n" + _block(B, "b changed", second), encoding="utf-8")
    assert is_stale(ws), "premise: the index is stale, so the live-status map reads the file"
    return ws


def _served(live: dict[str, str], bid: str, *, allow: frozenset[str]) -> bool:
    hits = with_live_statuses([{"_id": bid, "status": "active", "score": 1.0}], live)
    return [h["_id"] for h in admit_leg(hits, releases=frozenset(), allow=allow)] == [bid]


def test_each_text_status_is_kept_as_written(tmp_path: Path) -> None:
    live = live_statuses(_stale(tmp_path, "Status: active", "Status: pending"))
    assert live == {A: "active", B: "pending"}


def test_an_unreleased_pending_block_is_served_only_with_the_pending_widening(tmp_path: Path) -> None:
    live = live_statuses(_stale(tmp_path, "Status: active", "Status: pending"))
    assert _served(live, B, allow=frozenset({"pending"})) is True
    assert _served(live, B, allow=frozenset()) is False
    assert _served(live, A, allow=frozenset()) is True


def test_a_pending_first_block_keeps_its_text(tmp_path: Path) -> None:
    live = live_statuses(_stale(tmp_path, "Status: pending", "Status: active"))
    assert live == {A: "pending", B: "active"}
    assert _served(live, A, allow=frozenset({"pending"})) is True


def test_a_list_tombstone_in_the_first_block_becomes_the_plain_tombstone(tmp_path: Path) -> None:
    live = live_statuses(_stale(tmp_path, "Status: tombstoned\n- x", "Status: pending"))
    assert live == {A: "tombstoned", B: "pending"}


def test_an_empty_and_an_absent_status_map_to_the_unstated_text(tmp_path: Path) -> None:
    from mind_mem.admissibility import UNREADABLE_STATUS

    live = live_statuses(_stale(tmp_path, "Status:", "Type: inbox"))
    assert live == {A: "", B: ""}
    live = live_statuses(_stale(tmp_path / "2", "Status: quarantined\n- x", "Status: pending\n- x"))
    assert live == {A: UNREADABLE_STATUS, B: UNREADABLE_STATUS}

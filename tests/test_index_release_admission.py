# Copyright 2026 STARGA, Inc.
"""Which blocks the index serves when a release decision names them, for statuses that look like ids.

A release names blocks; a released block that is not a tombstone is served whatever else its status says,
also when that status text is the id of another block, and every released block is served, not only one.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mind_mem.block_store import _render_block
from mind_mem.init_workspace import init
from mind_mem.sqlite_index import build_index, query_index

A, B, C = "INBOX-20260101-001", "INBOX-20260101-002", "INBOX-20260101-003"
WORDS = {A: "aardvark", B: "bobolink", C: "caracal"}


def _release(released: tuple[str, ...]) -> dict[str, Any]:
    return {
        "_id": "D-20260102-001",
        "Statement": "Release approved.",
        "Date": "2026-01-02",
        "Status": "active",
        "Type": "decision",
        "Releases": list(released),
    }


def _markdown(tmp_path: Path, statuses: dict[str, str], released: tuple[str, ...]) -> str:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    text = "\n".join(
        _render_block({"_id": bid, "Statement": f"the {WORDS[bid]} note", "Date": "2026-01-01", "Status": status, "Type": "inbox"})
        for bid, status in statuses.items()
    )
    (Path(ws) / "memory" / "INBOX.md").write_text(text, encoding="utf-8")
    (Path(ws) / "decisions" / "DECISIONS.md").write_text(_render_block(_release(released)), encoding="utf-8")
    build_index(ws, incremental=False)
    return ws


def _served(ws: str) -> set[str]:
    found: set[str] = set()
    for bid, word in WORDS.items():
        if any(hit["_id"] == bid for hit in query_index(ws, word, limit=5)):
            found.add(bid)
    return found


def test_an_active_block_a_release_also_names_stays_served(tmp_path: Path) -> None:
    ws = _markdown(tmp_path, {A: "active", B: "pending"}, (A,))
    assert _served(ws) == {A}, "naming an already servable block in a release withdrew it"


def test_every_released_block_is_served_not_only_the_last(tmp_path: Path) -> None:
    ws = _markdown(tmp_path, {A: "pending", B: "pending", C: "pending"}, (A, B))
    assert _served(ws) == {A, B}


def test_a_released_block_whose_status_is_the_id_of_a_served_block_is_served(tmp_path: Path) -> None:
    ws = _markdown(tmp_path, {A: "active", B: A}, (B,))
    assert _served(ws) == {A, B}


def test_a_released_block_whose_status_is_a_released_id_is_served(tmp_path: Path) -> None:
    ws = _markdown(tmp_path, {A: "pending", B: C, C: "pending"}, (B, C))
    assert _served(ws) == {B, C}

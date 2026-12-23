# Copyright 2026 STARGA, Inc.
"""The admitted and withheld counts of the index, worked out here from the statuses and the release decision.

A pending block a release names is admitted, a tombstone a release names stays withheld, and an empty
workspace name reads the index of the current directory with no release set.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mind_mem.block_store import _render_block
from mind_mem.init_workspace import init
from mind_mem.sqlite_index import build_index, index_status

BLOCKS = {
    "INBOX-20260101-001": "active",
    "INBOX-20260101-002": "pending",  # released
    "INBOX-20260101-003": "tombstoned",  # released, stays withheld
    "INBOX-20260101-004": "pending",  # not released
    "INBOX-20260101-005": "Tombstoned ",  # not released
}
RELEASED = ("INBOX-20260101-002", "INBOX-20260101-003")


def _workspace(tmp_path: Path, released: tuple[str, ...]) -> str:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    text = "\n".join(
        _render_block({"_id": bid, "Statement": f"note {n}", "Date": "2026-01-01", "Status": status, "Type": "inbox"})
        for n, (bid, status) in enumerate(BLOCKS.items())
    )
    (Path(ws) / "memory" / "INBOX.md").write_text(text, encoding="utf-8")
    if released:
        release = {"_id": "D-20260102-001", "Statement": "Release approved.", "Date": "2026-01-02", "Status": "active", "Type": "decision"}
        release["Releases"] = list(released)
        (Path(ws) / "decisions" / "DECISIONS.md").write_text(_render_block(release), encoding="utf-8")
    build_index(ws, incremental=False)
    return ws


def _counts(ws: str) -> tuple[int, int, int]:
    wide = index_status(ws, include_withheld=True)
    return index_status(ws)["blocks"], wide["blocks"], wide["withheld"]


def test_a_release_admits_its_pending_block_and_never_its_tombstone(tmp_path: Path) -> None:
    admitted, whole, withheld = _counts(_workspace(tmp_path, RELEASED))
    assert whole - withheld == admitted
    assert withheld == 3, "the released pending block counted as withheld, or the released tombstone as admitted"


def test_with_no_release_every_withheld_status_is_counted(tmp_path: Path) -> None:
    admitted, whole, withheld = _counts(_workspace(tmp_path, ()))
    assert whole - withheld == admitted and withheld == 4


def test_an_empty_workspace_name_counts_the_current_directory_with_no_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path, RELEASED)
    monkeypatch.chdir(ws)
    admitted, whole, withheld = _counts("")
    assert (admitted, withheld) == (whole - 4, 4), "an empty workspace name read a release set or skipped the withheld rows"

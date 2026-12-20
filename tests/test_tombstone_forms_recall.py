# Copyright 2026 STARGA, Inc.
"""A recall serves no released block whose Markdown ``Status`` holds the tombstone in another form.

Two Markdown forms carry the tombstone word with more text:

* ``Status: tombstoned`` and a ``- x`` line below it parse to the list ``['tombstoned', 'x']``,
* ``Status: tombstoned`` and an indented ``x`` line parse to the text ``'tombstoned\\nx'``.

Both blocks are withheld although an active decision releases their id: on the
scan leg (no index), and on the index leg when the file changed after the index
was built (the live-status map reads the file again). Controls: the same
released block with ``Status: pending`` is served on both legs, and so is a
released list status with no tombstone item on the index leg.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mind_mem.block_parser import parse_file
from mind_mem.block_store import _render_block
from mind_mem.init_workspace import init
from mind_mem.sqlite_index import DB_REL_PATH

TERM = "zqtombforms"
T = "INBOX-20260101-001"
FORMS = {
    "list": ("Status: tombstoned\n- x", ["tombstoned", "x"]),
    "indented": ("Status: tombstoned\n  x", "tombstoned\nx"),
}


def _inbox_text(status_lines: str) -> str:
    return f"[{T}]\nStatement: {TERM} erased text\nDate: 2026-01-01\n{status_lines}\nType: inbox\n"


def _workspace(tmp_path: Path, status_lines: str, *, backend: str = "bm25") -> str:
    """One inbox block with *status_lines*, released by an active decision."""
    ws = str(tmp_path / "w")
    os.makedirs(ws)
    init(ws)
    config_path = Path(ws, "mind-mem.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["recall"]["backend"] = backend
    config_path.write_text(json.dumps(config), encoding="utf-8")
    Path(ws, "memory", "INBOX.md").write_text(_inbox_text(status_lines), encoding="utf-8")
    release = {"_id": "D-20260102-901", "Statement": "Release approved.", "Date": "2026-01-02", "Status": "active", "Type": "decision"}
    release["Releases"] = [T]
    Path(ws, "decisions", "DECISIONS.md").write_text(_render_block(release), encoding="utf-8")
    return ws


def _served(ws: str, *, include_pending: bool = False) -> bool:
    from mind_mem.recall import recall

    return T in [hit.get("_id") for hit in recall(ws, TERM, limit=5, include_pending=include_pending)]


@pytest.mark.parametrize("form", sorted(FORMS))
def test_the_markdown_forms_parse_to_a_list_and_to_a_text(tmp_path: Path, form: str) -> None:
    """The premise: these are the values the parser gives the admission check."""
    lines, parsed = FORMS[form]
    ws = _workspace(tmp_path, lines)
    blocks = [b for b in parse_file(os.path.join(ws, "memory", "INBOX.md")) if b.get("_id") == T]
    assert [b.get("Status") for b in blocks] == [parsed]


@pytest.mark.parametrize("include_pending", (False, True), ids=("plain", "include_pending"))
@pytest.mark.parametrize("form", sorted(FORMS))
def test_the_scan_leg_withholds_a_released_tombstone_of_each_form(tmp_path: Path, form: str, include_pending: bool) -> None:
    ws = _workspace(tmp_path, FORMS[form][0])
    assert not os.path.exists(os.path.join(ws, DB_REL_PATH)), "premise: no index, so recall reads the corpus"
    assert _served(ws, include_pending=include_pending) is False


def test_control_the_scan_leg_serves_a_released_pending_block(tmp_path: Path) -> None:
    assert _served(_workspace(tmp_path, "Status: pending")) is True


def _stale_index(tmp_path: Path, status_lines: str) -> str:
    """Index the block while it is released ``pending`` and served, then rewrite its Status with no reindex."""
    from mind_mem.sqlite_index import build_index, is_stale

    ws = _workspace(tmp_path, "Status: pending", backend="sqlite")
    build_index(ws, incremental=False)
    assert _served(ws) is True, "positive control: the indexed, released pending block is served"
    Path(ws, "memory", "INBOX.md").write_text(_inbox_text(status_lines), encoding="utf-8")
    assert is_stale(ws), "premise: the index is stale"
    return ws


@pytest.mark.parametrize("form", sorted(FORMS))
def test_a_stale_index_does_not_serve_a_released_tombstone_of_each_form(tmp_path: Path, form: str) -> None:
    ws = _stale_index(tmp_path, FORMS[form][0])
    assert _served(ws) is False


def test_control_a_stale_index_serves_a_released_list_status_with_no_tombstone(tmp_path: Path) -> None:
    ws = _stale_index(tmp_path, "Status: pending\n- x")
    assert _served(ws) is True

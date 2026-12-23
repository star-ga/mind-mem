# Copyright 2026 STARGA, Inc.
"""A release serves a block whose ``Status`` is a container, at the index build and at its doors.

A list, tuple, set or dict status is not on the allow-list, so only a release can admit it, and the release
admits it when it holds no tombstone word. The release check of the index compares ids only: a status that is
unhashable, or equal to the ``(id, status)`` pair of another block, does not change it.

* A Markdown block with a list status (``Status:`` and ``- `` lines), released: the build counts it as admitted
  and the FTS door and the graph boost serve it.
* A store row whose status is a tuple equal to another block's ``(id, status)`` pair, released: the same, and
  when it supersedes A, the build writes its supersede edge, so a query that matches only A brings it in above A.
"""

from __future__ import annotations

from typing import Any

import pytest
from _status_forms import A_ID, B_ID, StandInStore, new_workspace, release_block, store_blocks, store_workspace

from mind_mem.sqlite_index import build_index, query_index


def _served(ws: str) -> tuple[bool, bool]:
    graph = {h["_id"] for h in query_index(ws, "zebras", graph_boost=True)}
    assert A_ID in graph  # control: the graph query answers
    return B_ID in {h["_id"] for h in query_index(ws, "owls")}, B_ID in graph


@pytest.mark.parametrize("lines", ["Status:\n- pending\n- x\n", "Status:\n- active\n"], ids=["pending-x", "active"])
def test_a_released_markdown_block_with_a_list_status_is_served(tmp_path: Any, lines: str) -> None:
    a = f"[{A_ID}]\nStatus: active\nStatement: zebras note\n\n"
    b = f"[{B_ID}]\nStatement: owls payload\nSources: {A_ID}\n{lines}\n"
    ws = new_workspace(tmp_path / "ws", {"decisions/DECISIONS.md": a + release_block(True), "memory/IMPORTED.md": b})
    summary = build_index(ws, incremental=False)
    assert (summary["blocks_admitted"], summary["blocks_withheld"]) == (3, 0)
    assert _served(ws) == (True, True)


def test_a_released_store_row_whose_status_equals_another_blocks_pair_is_served(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    pair = (A_ID, "active")  # the (id, status) pair of block A in the same build
    ws = store_workspace(tmp_path / "ws", monkeypatch, pair, released=True)
    summary = build_index(ws)
    assert summary["source"] == "block_store"
    assert summary["blocks_admitted"] == 3
    assert _served(ws) == (True, True)


def test_a_released_store_row_whose_status_equals_another_blocks_pair_heads_the_block_it_supersedes(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = store_blocks((A_ID, "active"), released=True)
    rows[-1]["Supersedes"] = A_ID
    store = StandInStore(rows)
    ws = new_workspace(
        tmp_path / "ws",
        {"decisions/DECISIONS.md": release_block(True)},
        extra={"block_store": {"backend": "postgres", "dsn": "postgresql:///unused"}},
    )
    monkeypatch.setattr("mind_mem.storage.get_block_store", lambda workspace, config=None: store)
    build_index(ws)
    hits = [h["_id"] for h in query_index(ws, "zebras")]
    assert A_ID in hits  # control: the query matches A only
    assert B_ID in hits and hits.index(B_ID) < hits.index(A_ID)

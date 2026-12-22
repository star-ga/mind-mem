# Copyright 2026 STARGA, Inc.
"""Every door that reads the index ``status`` cell gives the RAW admission verdict.

Block A is admitted. Block B names A in ``Sources``, and the index writes the
edge both ways, so B is A's graph neighbour. B carries one row of the form
table. For each row, released and not released, the verdict ``V`` comes from
the raw predicate, and:

* the FTS door serves B exactly when ``V``;
* the build summary and ``index_status`` count B as admitted exactly when ``V``;
* the graph boost (``query_index(graph_boost=True)`` and the CLI ``--graph``)
  serves B, and boosts A ``via_graph``, exactly when ``V``;
* ``merkle_leaves(admitted_only=True)`` holds B exactly when ``V``.

A list status such as ``['active']`` is withheld on the raw value. When its
cell read ``active``, the graph boost served it and the counts admitted it.
A store row with ``set()`` is served on the raw value. When its cell read
``set()``, the counts withheld it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

import pytest
from _status_forms import A_ID, B_ID, FORM_IDS, FORMS, MARKDOWN, markdown_workspace, raw_status, store_workspace, verdict

from mind_mem._recall_core import recall
from mind_mem.block_parser import parse_file
from mind_mem.sqlite_index import build_index, index_status, merkle_leaves, query_index

RELEASED = pytest.mark.parametrize("released", [False, True], ids=["unreleased", "released"])


def _check_doors(ws: str, summary: dict, v: bool, b_rows: int) -> None:
    """*b_rows*: 1 when B has a row in ``blocks`` (always on Markdown, only when admitted on a store)."""
    assert (B_ID in {h["_id"] for h in query_index(ws, "owls")}) is v
    withheld = b_rows - int(v)
    assert (summary["blocks_admitted"], summary["blocks_withheld"]) == (2 + int(v), withheld)
    assert index_status(ws)["blocks"] == 2 + int(v)
    assert index_status(ws, include_withheld=True)["withheld"] == withheld
    hits = {h["_id"]: h for h in query_index(ws, "zebras", graph_boost=True)}
    assert (B_ID in hits) is v
    assert bool(hits[A_ID].get("via_graph")) is v
    assert (B_ID in {bid for bid, _h in merkle_leaves(ws, admitted_only=True)}) is v
    assert (B_ID in {bid for bid, _h in merkle_leaves(ws)}) is bool(b_rows)


@RELEASED
@pytest.mark.parametrize(("label", "raw"), FORMS, ids=FORM_IDS)
def test_store_row_cell_gives_the_raw_verdict(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, label: str, raw: object, released: bool
) -> None:
    ws = store_workspace(tmp_path / "ws", monkeypatch, raw, released)
    v = verdict(raw, released)
    summary = build_index(ws)
    assert summary["source"] == "block_store"
    # The store path admits upstream (``iter_active_blocks``): only an admitted B has a row.
    _check_doors(ws, summary, v, b_rows=int(v))


@RELEASED
@pytest.mark.parametrize("label", sorted(MARKDOWN))
def test_markdown_cell_gives_the_raw_verdict(tmp_path: Any, label: str, released: bool) -> None:
    raw = dict(FORMS)[label]
    ws = markdown_workspace(tmp_path / "ws", label, released)
    parsed = {b["_id"]: b.get("Status") for b in parse_file(os.path.join(ws, "memory/IMPORTED.md"))}
    assert parsed[B_ID] == raw_status(raw)  # control: the parser really gives this form
    v = verdict(raw, released)
    summary = build_index(ws, incremental=False)
    _check_doors(ws, summary, v, b_rows=1)


def _cli(ws: str, *args: str) -> str:
    done = subprocess.run(
        [sys.executable, "-m", "mind_mem.sqlite_index", *args, "-w", ws],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=True,
    )
    return done.stdout


@pytest.mark.parametrize(("label", "served"), [("list-active", False), ("text-active", True), ("text-quarantined", False)])
def test_cli_graph_query_serves_a_neighbour_exactly_when_admitted(tmp_path: Any, label: str, served: bool) -> None:
    """The CLI door of the report: ``query --graph`` from an admitted block to B."""
    ws = markdown_workspace(tmp_path / "ws", label, released=False)
    _cli(ws, "build", "--full")
    assert (B_ID in _cli(ws, "query", "-q", "owls")) is served
    graph = _cli(ws, "query", "-q", "zebras", "--graph")
    assert A_ID in graph  # control: the query itself answers
    assert (B_ID in graph) is served


@pytest.mark.parametrize(
    ("label", "released"),
    [("list-active", False), ("list-active", True), ("text-active", False), ("text-quarantined", False)],
)
def test_recall_multi_hop_graph_boost_gives_the_raw_verdict(tmp_path: Any, label: str, released: bool) -> None:
    """``recall`` on the sqlite backend, a multi-hop query: a withheld B passes no boost to A."""
    ws = markdown_workspace(tmp_path / "ws", label, released, backend="sqlite")
    build_index(ws, incremental=False)
    v = verdict(dict(FORMS)[label], released)
    hits = {h["_id"]: h for h in recall(ws, "zebras relationship")}
    assert A_ID in hits  # control: the query answers
    assert (B_ID in hits) is v
    assert bool(hits[A_ID].get("via_graph")) is v

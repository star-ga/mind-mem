# Copyright 2026 STARGA, Inc.
"""The erase plan reads the edge table the same way for each workspace path and each stored id text.

* A workspace named ``""`` (the working directory) reads its edge table as its full path does: no table file
  and a table without the ``kind`` column give no edge and no refusal, and a ``derives = 1`` row joins the walk.
* An index file that holds no table gives no edge and no refusal.
* An edge id spelled like a column or a table of the edge store (``kind``, ``co_retrieval``) is an id like any other.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from mind_mem.derivation_closure import RELATION_EDGE, plan_delete
from mind_mem.init_workspace import init

S, X1, X2 = "D-20260101-761", "D-20260101-762", "D-20260101-763"
BLOCK = "[{0}]\nType: Decision\nDate: 2026-01-01\nStatement: s {0}\nStatus: active\n\n"
DB = Path(".mind-mem-index") / "recall.db"


def _workspace(tmp_path: Path, ddl: str | None = None, rows: list[tuple[object, ...]] = ()) -> Path:
    ws = tmp_path / "ws"
    init(str(ws))
    with open(ws / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write(BLOCK.format(S) + BLOCK.format(X1) + BLOCK.format(X2))
    os.makedirs(ws / DB.parent, exist_ok=True)
    if os.path.exists(ws / DB):
        os.remove(ws / DB)
    if ddl is not None:
        with sqlite3.connect(ws / DB) as con:
            con.execute(ddl)
            if rows:
                con.executemany(f"INSERT INTO co_retrieval VALUES ({', '.join('?' for _ in rows[0])})", rows)  # nosec B608 — placeholders only
    return ws


def _plan_in_cwd(ws: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, str], dict[str, str]]:
    monkeypatch.chdir(ws)
    plan = plan_delete("", [S])
    return dict(plan.reached), dict(plan.absent)


def test_the_working_directory_with_no_edge_file_reaches_nothing_and_does_not_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _workspace(tmp_path)
    assert not (ws / DB).exists(), "premise: no edge file"
    assert _plan_in_cwd(ws, monkeypatch) == ({}, {})


def test_the_working_directory_with_no_kind_column_reaches_nothing_and_does_not_refuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _workspace(tmp_path, "CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, weight REAL)", [(X1, S, 1.0)])
    assert _plan_in_cwd(ws, monkeypatch) == ({}, {})


def test_the_working_directory_reads_a_derives_row_of_another_kind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ddl = "CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, kind TEXT, derives INTEGER)"
    ws = _workspace(tmp_path, ddl, [(X1, S, "derived_from", 0), (X2, S, "supports", 1)])
    assert _plan_in_cwd(ws, monkeypatch) == ({X1: RELATION_EDGE, X2: RELATION_EDGE}, {})


def test_an_index_file_with_no_table_gives_no_edge_and_no_refusal(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, "CREATE TABLE other (x TEXT)")
    with sqlite3.connect(ws / DB) as con:
        con.execute("DROP TABLE other")
    plan = plan_delete(str(ws), [S])
    assert (dict(plan.reached), dict(plan.absent)) == ({}, {})


@pytest.mark.parametrize("name", ["kind", "mem1_id", "derives", "co_retrieval"])
def test_an_edge_id_spelled_like_a_column_or_a_table_is_walked(tmp_path: Path, name: str) -> None:
    ddl = "CREATE TABLE co_retrieval (mem1_id TEXT, mem2_id TEXT, kind TEXT, derives INTEGER)"
    ws = _workspace(tmp_path, ddl, [(name, S, "derived_from", 0), (X1, name, "derived_from", 0)])
    plan = plan_delete(str(ws), [S])
    assert dict(plan.reached) == {X1: RELATION_EDGE}
    assert dict(plan.absent) == {name: RELATION_EDGE}

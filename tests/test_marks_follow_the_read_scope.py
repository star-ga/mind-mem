# Copyright 2026 STARGA, Inc.
"""A caller who may not read a block does not change its marks, and a file that comes back is found again."""

from __future__ import annotations

import json
import os
import sqlite3

import pytest
from test_read_surface_acl_tools import call, registered, ws  # noqa: F401  (fixtures)

from mind_mem import sqlite_index
from mind_mem.init_workspace import init


def _flags(path: str) -> list[str]:
    with sqlite3.connect(os.path.join(path, ".mind-mem-index", "causal.db")) as conn:
        return sorted(row[0] for row in conn.execute("SELECT block_id FROM staleness_flags"))


@pytest.mark.parametrize("who, block, goes", [("eve", "D-ROOT-ACT", False), ("eve", "D-SHARED-ACT", True), ("ops", "D-ROOT-ACT", True)])
def test_a_staleness_flag_is_cleared_only_by_a_caller_who_sees_the_block(who: str, block: str, goes: bool, ws, call, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")  # the two marks need it already; the read scope of the agent holds as well
    assert block in _flags(str(ws))
    answer = json.loads(call("stale_blocks", who, clear_block_id=block))
    assert answer["was_stale"] is goes and (block in _flags(str(ws))) is not goes


@pytest.mark.parametrize("who, updated", [("eve", False), ("ops", True)])
def test_the_importance_of_a_hidden_block_is_not_computed_for_the_caller(who: str, updated: bool, ws, call, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    answer = json.loads(call("memory_evolution", who, block_id="D-ROOT-ACT", action="update"))
    assert (answer.get("action") == "updated") is updated


def test_a_corpus_file_that_goes_and_comes_back_is_found_again(tmp_path) -> None:
    path = str(tmp_path / "ws")
    init(path)
    name = os.path.join(path, "decisions", "DECISIONS.md")
    with open(name, "a", encoding="utf-8") as handle:
        handle.write("\n[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: The quokka is chosen.\n\n---\n")

    def found() -> list[str]:
        sqlite_index.build_index(path)
        return [str(hit.get("_id")) for hit in sqlite_index.query_index(path, "quokka", limit=5)]

    assert found() == ["D-20260101-001"]
    os.rename(name, name + ".aside")
    assert found() == []
    os.rename(name + ".aside", name)
    assert found() == ["D-20260101-001"]

# Copyright 2026 STARGA, Inc.
"""A list or dict ``Status``/``DiaID`` must not stop the index build.

The block parser turns a field into a list when a ``- item`` line follows it
(``Status: active`` then ``- note``), and a bare ``Status:`` line parses to
``[]``. The index bound those values raw as SQLite parameters, which raised
``ProgrammingError`` part way through ``build_index``. The write connection
kept its open transaction, so a second writer got ``database is locked``,
and every corpus file after the bad one stayed out of the index.

Admission is still decided on the RAW value: a populated list is a status the
allow-list cannot read, so it stays withheld unless a release names the id.
Only the text bound into the ``status`` and ``dia_id`` columns changes.
"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

import pytest

import mind_mem.sqlite_index as sqlite_index
from mind_mem._recall_core import recall
from mind_mem.block_parser import parse_file
from mind_mem.init_workspace import init
from mind_mem.sqlite_index import build_index, query_index

RELEASE = "[D-20260101-009]\nStatus: active\nReleases: IMP-20260101-001\nStatement: release decision\n\n"
ALICE = "Alice moved to Berlin in 2024 and works at Acme as an engineer near the"  # yields one fact card
ZEBRAS = "[D-20260101-001]\nStatement: alpha fact about zebras\nStatus: active\n\n"
TIGERS = "[T-20260101-001]\nStatement: gamma task about tigers\nStatus: active\n\n"


def _ws(tmp_path: Any, files: dict[str, str], config: dict | None = None) -> str:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    for rel, text in files.items():
        path = os.path.join(ws, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n" + text)
    cfg_path = os.path.join(ws, "mind-mem.json")
    with open(cfg_path, encoding="utf-8") as handle:
        cfg = json.load(handle)
    cfg["recall"] = {**(cfg.get("recall") or {}), "backend": "scan", "vector_enabled": False}
    cfg.update(config or {})
    with open(cfg_path, "w", encoding="utf-8") as handle:
        json.dump(cfg, handle)
    return ws


def _index(ws: str, word: str, agent: str | None = None) -> set[str]:
    return {hit["_id"] for hit in query_index(ws, word, agent_id=agent)}


def _scan(ws: str, word: str) -> set[str]:
    return {hit["_id"] for hit in recall(ws, word)}


def _second_writer_commits(ws: str) -> bool:
    """A separate connection can take the write lock of the index database."""
    con = sqlite3.connect(sqlite_index._db_path(ws), timeout=0.2)
    try:
        con.execute("CREATE TABLE IF NOT EXISTS probe_second_writer (x)")
        con.commit()
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        con.close()


def test_a_list_item_below_status_does_not_stop_the_index(tmp_path: Any) -> None:
    ws = _ws(
        tmp_path,
        {
            "decisions/DECISIONS.md": ZEBRAS
            + f"[D-20260101-002]\nType: Decision\nStatement: {ALICE} lions.\nStatus: active\n- stray list item\n\n",
            "tasks/TASKS.md": TIGERS,
        },
    )
    parsed = [b.get("Status") for b in parse_file(os.path.join(ws, "decisions/DECISIONS.md")) if b.get("_id") == "D-20260101-002"]
    assert parsed == [["active", "stray list item"]]  # control: the fixture really holds a list status

    build_index(ws, incremental=False)
    assert _second_writer_commits(ws)
    assert _index(ws, "tigers") == {"T-20260101-001"}  # the file after the bad one is indexed
    assert _index(ws, "zebras") == {"D-20260101-001"}
    # A populated list is no readable status: withheld on both legs.
    assert _index(ws, "lions") == set() == _scan(ws, "lions")


def test_a_list_dia_id_does_not_stop_the_index(tmp_path: Any) -> None:
    ws = _ws(
        tmp_path,
        {
            "decisions/DECISIONS.md": f"[D-20260101-005]\nStatement: {ALICE} walruses.\nStatus: active\nDiaID: s1\n- s2\n\n",
            "tasks/TASKS.md": TIGERS,
        },
    )
    build_index(ws, incremental=False)
    assert [h.get("DiaID") for h in query_index(ws, "walruses")] == ["s1\ns2"]  # one item per line
    con = sqlite3.connect(sqlite_index._db_path(ws))
    cells = dict(con.execute("SELECT id, dia_id FROM blocks WHERE id LIKE 'D-20260101-005%'").fetchall())
    con.close()
    assert cells == {"D-20260101-005": "s1\ns2", "D-20260101-005::F1": "s1\ns2"}  # the fact row too
    assert _index(ws, "tigers") == {"T-20260101-001"}


def test_a_bare_status_line_is_unstated_and_served(tmp_path: Any) -> None:
    ws = _ws(tmp_path, {"decisions/DECISIONS.md": "[D-20260101-003]\nType: Decision\nStatement: bare status about otters\nStatus:\n\n"})
    parsed = [b.get("Status") for b in parse_file(os.path.join(ws, "decisions/DECISIONS.md")) if b.get("_id") == "D-20260101-003"]
    assert parsed == [[]]  # measured: the parser gives an empty list for a bare ``Status:``

    build_index(ws, incremental=False)
    assert _index(ws, "otters") == {"D-20260101-003"} == _scan(ws, "otters")


def test_a_list_status_in_a_namespace_file_does_not_stop_the_index(tmp_path: Any) -> None:
    ws = _ws(
        tmp_path,
        {
            "shared/decisions/DECISIONS.md": "[D-20260101-006]\nStatement: shared fact about badgers\nStatus:\nDiaID: s1\n- s2\n\n",
            "tasks/TASKS.md": TIGERS,
        },
    )
    acl = {"default_policy": "read", "agents": {"eve": {"namespaces": ["shared"], "read": ["shared"], "write": []}}}
    with open(os.path.join(ws, "mind-mem-acl.json"), "w", encoding="utf-8") as handle:
        json.dump(acl, handle)
    build_index(ws, incremental=False)
    assert _second_writer_commits(ws)
    assert [h.get("DiaID") for h in query_index(ws, "badgers", agent_id="eve")] == ["s1\ns2"]
    assert _index(ws, "tigers") == {"T-20260101-001"}


def test_a_released_block_with_a_list_status_is_served(tmp_path: Any) -> None:
    ws = _ws(
        tmp_path,
        {
            "memory/IMPORTED.md": "[IMP-20260101-001]\nStatement: released import about pelicans\nStatus: active\n- stray item\n\n"
            "[IMP-20260101-002]\nStatement: unreleased import about pelicans\nStatus: active\n- stray item\n\n",
            "decisions/DECISIONS.md": RELEASE,
            "tasks/TASKS.md": TIGERS,
        },
    )
    build_index(ws, incremental=False)
    assert _index(ws, "tigers") == {"T-20260101-001"}
    # The release admits its id; the unreleased twin stays withheld (raw admission).
    assert _index(ws, "pelicans") == {"IMP-20260101-001"} == _scan(ws, "pelicans")


def test_a_released_store_block_with_a_dict_status_is_served(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    store_blocks = [
        {"_id": "D-20260101-009", "Status": "active", "Releases": "IMP-20260101-001", "Statement": "release decision"},
        {"_id": "IMP-20260101-001", "Status": {"state": "active"}, "Statement": "store import about narwhals"},
        {"_id": "IMP-20260101-003", "Status": {"state": "active"}, "Statement": "unreleased import about narwhals"},
    ]

    class _Store:
        def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
            return [dict(b) for b in store_blocks]

    ws = _ws(
        tmp_path,
        {"decisions/DECISIONS.md": RELEASE},
        {"block_store": {"backend": "postgres", "dsn": "postgresql:///unused"}},
    )
    monkeypatch.setattr("mind_mem.storage.get_block_store", lambda workspace, config=None: _Store())
    build_index(ws)
    assert _second_writer_commits(ws)
    assert _index(ws, "narwhals") == {"IMP-20260101-001"}


def test_a_failed_build_leaves_no_open_write_transaction(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _ws(tmp_path, {"decisions/DECISIONS.md": ZEBRAS, "tasks/TASKS.md": TIGERS})
    build_index(ws, incremental=False)
    real = sqlite_index._update_file_state

    def failing(conn: sqlite3.Connection, workspace: str, rel_path: str) -> None:
        if rel_path.endswith("TASKS.md"):
            raise RuntimeError("forced failure")
        real(conn, workspace, rel_path)

    monkeypatch.setattr(sqlite_index, "_update_file_state", failing)
    with pytest.raises(RuntimeError, match="forced failure"):
        build_index(ws, incremental=False)
    assert _second_writer_commits(ws)
    monkeypatch.setattr(sqlite_index, "_update_file_state", real)
    build_index(ws, incremental=True)
    assert _index(ws, "tigers") == {"T-20260101-001"}
    assert _index(ws, "zebras") == {"D-20260101-001"}


def test_a_released_tombstone_list_gets_one_verdict_on_both_legs(tmp_path: Any) -> None:
    """``Status: tombstoned`` plus a ``- x`` line, on a released id.

    The index leg used to raise here, so only the scan leg gave a verdict.
    Both legs must now give the SAME verdict for the block.
    """
    ws = _ws(
        tmp_path,
        {
            "memory/IMPORTED.md": "[IMP-20260101-001]\nStatement: tombstone list about cormorants\nStatus: tombstoned\n- x\n\n",
            "decisions/DECISIONS.md": RELEASE,
        },
    )
    build_index(ws, incremental=False)
    assert _index(ws, "cormorants") == _scan(ws, "cormorants")


def _fail_on_tasks(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    real = sqlite_index._update_file_state

    def failing(conn: sqlite3.Connection, workspace: str, rel_path: str) -> None:
        if rel_path.endswith("TASKS.md"):
            raise error
        real(conn, workspace, rel_path)

    monkeypatch.setattr(sqlite_index, "_update_file_state", failing)


def _committed_rows(ws: str, rel_path: str) -> int:
    con = sqlite3.connect(sqlite_index._db_path(ws), timeout=0.2)
    try:
        return int(con.execute("SELECT COUNT(*) FROM blocks WHERE file = ?", (rel_path,)).fetchone()[0])
    finally:
        con.close()


def test_an_interrupt_mid_build_also_rolls_back(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A KeyboardInterrupt is no ``Exception``: the rollback must still run."""
    ws = _ws(tmp_path, {"decisions/DECISIONS.md": ZEBRAS, "tasks/TASKS.md": TIGERS})
    _fail_on_tasks(monkeypatch, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        build_index(ws, incremental=False)
    assert _second_writer_commits(ws)


def test_a_failed_file_is_rolled_back_not_committed(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The rows of the file that failed are not in the index afterwards."""
    ws = _ws(tmp_path, {"decisions/DECISIONS.md": ZEBRAS})
    build_index(ws, incremental=False)
    with open(os.path.join(ws, "tasks/TASKS.md"), "a", encoding="utf-8") as handle:
        handle.write("\n" + TIGERS)
    _fail_on_tasks(monkeypatch, RuntimeError("forced failure"))
    with pytest.raises(RuntimeError, match="forced failure"):
        build_index(ws, incremental=True)
    assert _committed_rows(ws, "tasks/TASKS.md") == 0
    assert _committed_rows(ws, "decisions/DECISIONS.md") == 1  # control: the earlier build stays

# Copyright 2026 STARGA, Inc.
"""``mm doctor --rebuild-cache`` exits 0 only when the rebuild completed and every later check passes.

The rebuild runs before the checks. Each fault below comes after a rebuild
that completed, at the read of the store that the parity makes. The report
names each check that failed in ``failed_checks``.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from typing import Any

import pytest
from _doctor_store import db_path, doctor, row, store_ws
from _status_forms import new_workspace

A_ID = "D-20260101-001"
MALFORMED = {"v4": {"vocabulary": {"enabled": True}}, "vocabularies": {"block_kind": {"values": "decision"}}}


def _sql(statement: str) -> Callable[[str, Any], None]:
    def fault(ws: str, _store: Any) -> None:
        conn = sqlite3.connect(db_path(ws))
        try:
            conn.execute(statement)
            conn.commit()
        finally:
            conn.close()

    return fault


def _new_row(_ws: str, store: Any) -> None:
    store.rows = [*store.rows, row("D-20260101-002", "lions note")]


def _bad_vocabulary(ws: str, _store: Any) -> None:
    with open(f"{ws}/mind-mem.json", encoding="utf-8") as handle:
        config = json.load(handle)
    with open(f"{ws}/mind-mem.json", "w", encoding="utf-8") as handle:
        json.dump({**config, **MALFORMED}, handle)


FAULTS: dict[str, Callable[[str, Any], None]] = {
    "in_sync": _new_row,
    "fts_index_empty": _sql("DELETE FROM blocks_fts"),
    "cache_rows_without_index_meta": _sql("DELETE FROM index_meta"),
    "vocabularies": _bad_vocabulary,
}


@pytest.mark.parametrize("flags", [("--rebuild-cache",), ("--rebuild-cache", "--migrate-recall-log")], ids=["rebuild", "both-flags"])
@pytest.mark.parametrize("check", FAULTS)
def test_a_check_that_fails_after_a_good_rebuild_gives_exit_status_1(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], check: str, flags: tuple[str, ...]
) -> None:
    ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    rc, report, _out = doctor(monkeypatch, capsys, *flags)
    assert (rc, "failed_checks" in report) == (0, False), report  # control: no fault
    reads: list[None] = []
    get_all = store.get_all

    def read(**kw: Any) -> list[dict[str, Any]]:
        reads.append(None)
        if len(reads) == 2:  # the rebuild read the store first
            FAULTS[check](ws, store)
        return get_all(**kw)

    monkeypatch.setattr(store, "get_all", read)
    rc, report, _out = doctor(monkeypatch, capsys, *flags)
    action = next(a["rebuild_cache"] for a in report["actions"] if "rebuild_cache" in a)
    assert (len(reads), action["written"], action["errors"]) == (2, 1, 0), report  # the rebuild completed
    assert (rc, report["failed_checks"]) == (1, [check]), report


def test_a_rebuild_that_fails_is_named_first(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _ws, store = store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    doctor(monkeypatch, capsys, "--rebuild-cache")
    reads: list[None] = []
    get_all = store.get_all

    def read(**kw: Any) -> list[dict[str, Any]]:
        reads.append(None)
        if len(reads) == 1:
            raise RuntimeError("server is down")
        return get_all(**kw)

    monkeypatch.setattr(store, "get_all", read)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert (rc, report["in_sync"], report["failed_checks"]) == (1, True, ["rebuild_cache"]), report  # the old cache is still good


def test_the_read_only_doctor_names_what_failed(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    store_ws(tmp_path / "ws", monkeypatch, [row(A_ID, "zebras note")])
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (rc, report["failed_checks"]) == (1, ["in_sync", "fts_index_empty"]), report
    rc, report, _out = doctor(monkeypatch, capsys, "--migrate-recall-log")
    assert (rc, report["failed_checks"]) == (0, ["in_sync", "fts_index_empty"]), report  # that flag alone repairs another table


def test_the_flag_on_a_markdown_workspace_reports_a_failed_check(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No rebuild runs there, and the checks still decide the exit status."""
    ws = new_workspace(tmp_path / "ws", {}, backend="sqlite")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.chdir(ws)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert (rc, report["actions"]) == (0, []), report  # control
    _bad_vocabulary(ws, None)
    rc, report, _out = doctor(monkeypatch, capsys, "--rebuild-cache")
    assert (rc, report["actions"], report["failed_checks"]) == (1, [], ["vocabularies"]), report


def test_a_config_variable_that_another_test_left_does_not_decide_the_checks(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``MIND_MEM_CONFIG`` names the config whose flags count, so one left behind switched the vocabulary check off."""
    ws = new_workspace(tmp_path / "ws", {}, backend="sqlite")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_CONFIG", str(tmp_path / "gone" / "mind-mem.json"))
    monkeypatch.chdir(ws)
    _bad_vocabulary(ws, None)
    rc, report, _out = doctor(monkeypatch, capsys)
    assert (rc, report["failed_checks"]) == (1, ["vocabularies"]), report

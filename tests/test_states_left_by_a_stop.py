# Copyright 2026 STARGA, Inc.
"""States that a stopped step leaves: a removed file, a folder swap, a rollback without room on the disk, a nested end."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import pytest
from _reason_screen_fixtures import REASON, applied, files_holding, ledger_entries, rollback, set_policy
from test_undo_operator_steps import ws as store_ws  # noqa: F401  (a fixture)

from mind_mem import _fault_points, apply_engine, sqlite_index
from mind_mem.block_create import BlockStoreError
from mind_mem.data_marking import strip_markers
from mind_mem.init_workspace import init
from mind_mem.wal_resolve import wal_replay

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")


@pytest.fixture
def ws(tmp_path) -> str:
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    return path


BLOCK = "\n[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: The quokka is chosen.\n\n---\n"


def _found(ws: str) -> list[str]:
    return [str(hit.get("_id")) for hit in sqlite_index.query_index(ws, "quokka", limit=5)]


@pytest.mark.parametrize("unread", [False, True], ids=["control", "unread once"])
@pytest.mark.parametrize("name", ["decisions/DECISIONS.md", "decisions/extra.md"])
def test_a_removed_file_leaves_the_index(name: str, unread: bool, ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    path = os.path.join(ws, *name.split("/"))
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(BLOCK)
    sqlite_index.build_index(ws)
    assert _found(ws) == ["D-20260101-001"]
    if unread:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\nmore text\n")
        real = sqlite_index.start_reader

        def start(root: str):
            read = real(root)

            def once(file: str):
                if file == path:
                    raise PermissionError(13, "Permission denied")
                return read(file)

            return once

        with monkeypatch.context() as patch:
            patch.setattr(sqlite_index, "start_reader", start)
            sqlite_index.build_index(ws)
    os.remove(path)
    sqlite_index.build_index(ws)
    assert _found(ws) == [], f"stale={sqlite_index.is_stale(ws)}"


REWIND = """
import contextlib, os, sys
from mind_mem import apply_engine
ws, snap, kill = sys.argv[1:4]
real = os.rename
def rename(src, dst, *a, **k):
    if kill == "kill" and os.path.basename(str(dst)) == "memory" and str(src).endswith(".rollback_tmp"):
        os._exit(17)
    return real(src, dst, *a, **k)
os.rename = rename
apply_engine.rewind_snapshot(ws, snap)
"""


def _rewind(ws: str, snap: str, kill: str) -> int:
    env = {**os.environ, "PYTHONPATH": SRC, "MIND_MEM_SCOPE": "admin"}
    done = subprocess.run([sys.executable, "-c", REWIND, ws, snap, kill], env=env, capture_output=True, encoding="utf-8", timeout=100)
    assert done.returncode in (0, 17), done.stderr[-1500:]
    return done.returncode


@pytest.mark.parametrize("killed", [False, True], ids=["control", "killed in the swap"])
def test_a_rewind_again_after_a_kill_in_the_swap_keeps_the_later_files(killed: bool, ws: str) -> None:
    memory = os.path.join(ws, "memory")
    with open(os.path.join(memory, "2026-01-01.md"), "w", encoding="utf-8") as handle:
        handle.write("of the snapshot\n")
    snap = apply_engine.create_snapshot(ws, "20260101-000000")
    os.remove(os.path.join(snap, "MANIFEST.json"))
    with open(os.path.join(memory, "2026-01-02.md"), "w", encoding="utf-8") as handle:
        handle.write("a later day\n")
    assert _rewind(ws, snap, "go") == 0
    rows = open(os.path.join(memory, "evidence_chain.jsonl"), encoding="utf-8").read().splitlines()
    assert rows and os.path.isfile(os.path.join(memory, "2026-01-02.md"))
    if killed:
        assert _rewind(ws, snap, "kill") == 17
        shutil.copytree(os.path.join(ws, "memory.rollback_old"), memory)
        with pytest.raises(BlockStoreError, match="made since"):  # a new folder beside both: none of the three goes
            apply_engine.take_back_swaps(ws)
        shutil.rmtree(memory)
        assert not os.path.exists(memory) and os.path.isfile(os.path.join(ws, "memory.rollback_old", "2026-01-02.md"))
    assert _rewind(ws, snap, "go") == 0
    now = open(os.path.join(memory, "evidence_chain.jsonl"), encoding="utf-8").read().splitlines()
    print(sorted(os.listdir(ws)), sorted(os.listdir(memory)), len(rows), len(now))
    assert os.path.isfile(os.path.join(memory, "2026-01-02.md")), "the later day is lost"
    assert now[: len(rows)] == rows, f"the ledger lost its rows: {len(rows)} before, {len(now)} now"


@pytest.mark.parametrize(
    "form", [("</evi", "dence>"), ("&lt;/evi", "dence&gt;"), ("&#60;/evi", "dence&#62;")], ids=["plain", "named", "number"]
)
def test_a_deeply_nested_end_does_not_survive(form: tuple[str, str]) -> None:
    text = ""
    for _ in range(12):
        text = form[0] + text + form[1]
    assert form[0] + form[1] not in strip_markers(text)


@pytest.mark.parametrize("store_ws", ["markdown"], indirect=True)
def test_the_ledger_says_not_stored_only_of_a_reason_that_is_on_no_disk(store_ws, monkeypatch) -> None:  # noqa: F811
    _pid, snap = applied(store_ws, monkeypatch)
    set_policy(store_ws, "redact")

    def full(point: str) -> None:
        if point == "undo_file":
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(_fault_points, "_ARMED", full)
    with pytest.raises(OSError, match="No space left"):
        rollback(store_ws, snap, REASON)
    monkeypatch.setattr(_fault_points, "_ARMED", None)
    said = [row["reason"] for row in ledger_entries(store_ws, "rollback.reason")]
    at_once = files_holding(store_ws, "the change quoted")
    wal_replay(store_ws)
    later = files_holding(store_ws, "the change quoted")
    assert not (any("not stored" in line for line in said) and (at_once or later)), (said, at_once, later)


def test_a_layout_marker_does_not_stay(ws: str) -> None:
    from mind_mem import maintenance_migrate

    maintenance_migrate.migrate_maintenance(ws, verbose=False)
    assert not os.path.lexists(os.path.join(ws, "maintenance", ".layout-started"))


def test_release_refresh_keeps_vanished_file_deletions(ws, monkeypatch):
    path = os.path.join(ws, "decisions", "extra.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(BLOCK)
    sqlite_index.build_index(ws)
    assert _found(ws) == ["D-20260101-001"]
    os.remove(path)
    monkeypatch.setattr(sqlite_index, "_release_set", lambda workspace: frozenset({"D-20260101-002"}))
    sqlite_index.build_index(ws, incremental=True)
    assert _found(ws) == []
    assert not sqlite_index.is_stale(ws)

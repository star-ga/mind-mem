# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "folders" fixture as its argument)
"""An operator rollback takes back exactly what its apply landed, or refuses with a reason.

Up to the 5.0.4 review ``rollback`` (MCP ``rollback_proposal``) on Postgres
left the records the apply created active and still reported success, and on
Markdown a rollback of an older apply removed records that a later apply or
another door wrote into the same file. Two applies in one second on one
Postgres schema shared one snapshot id, so the second replaced the first
one's snapshot. The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip
without it.
"""

from __future__ import annotations

import contextlib
import datetime
import io
import json
import os

import pytest
from test_apply_rollback_rows import _apply, _rows, _seed, _stage, folders  # noqa: F401  (a fixture: two folders on one schema)

from mind_mem import apply_engine
from mind_mem.apply_state import STATE_FILE
from mind_mem.storage import get_block_store

TARGET, OTHER = "D-20261201-001", "D-20261201-002"


def _ts(message: str) -> str:
    return os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].strip()))


def _clear_window(path: str) -> None:
    """Let a second apply run at once (the ten-minute window between applies is a separate guard)."""
    state_path = os.path.join(path, "memory", "intel-state.json")
    with open(state_path, encoding="utf-8") as handle:
        state = json.load(handle)
    state["last_apply_ts"] = "2020-01-01T00:00:00Z"
    with open(state_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle)


def _rollback(path: str, ts: str) -> tuple[bool, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ok = apply_engine.rollback(path, ts, reason="operator rollback in a test")
    return ok, out.getvalue()


def _applied(path: str, target: str, who: str) -> tuple[str, str]:
    proposal_id, new_id = _stage(path, target, who)
    ok, message = _apply(path, proposal_id)
    assert ok, message
    _clear_window(path)
    return _ts(message), new_id


def _status(path: str, block_id: str) -> str | None:
    block = get_block_store(path).get_by_id(block_id)
    return None if block is None else str(block.get("Status"))


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_an_operator_rollback_takes_back_the_record_its_apply_created(folders) -> None:
    path = folders[0]
    before = _rows(path, rewritten=TARGET)
    ts, new_id = _applied(path, TARGET, "alpha")
    assert _status(path, new_id) == "active" and _status(path, TARGET) == "superseded"
    ok, out = _rollback(path, ts)
    assert ok, out
    assert new_id not in _rows(path), "the record the apply created is still stored after the rollback"
    assert _rows(path, rewritten=TARGET) == before
    assert _status(path, TARGET) == "active"


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_rollback_is_refused_when_a_later_apply_rewrote_a_record_it_landed(folders) -> None:
    path = folders[0]
    ts_a, first = _applied(path, TARGET, "alpha")
    _ts_b, second = _applied(path, first, "bravo")  # the later apply supersedes the record the first one created
    before = _rows(path)
    ok, out = _rollback(path, ts_a)
    assert not ok and "changed after this apply" in out, out
    assert _rows(path) == before, "a refused rollback changed the store"
    assert _status(path, second) == "active" and _status(path, first) == "superseded"


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_rollback_never_removes_a_record_written_after_the_apply(folders) -> None:
    path = folders[0]
    ts, new_id = _applied(path, TARGET, "alpha")
    _seed(path, [("D-20261203-001", "Written by another door after the apply.")])
    ok, out = _rollback(path, ts)
    assert _status(path, "D-20261203-001") == "active", "the rollback removed a record written after the apply"
    if len(folders) == 1:  # Markdown restores whole files: the file changed, so the rollback is refused
        assert not ok and "decisions/DECISIONS.md changed after this apply" in out, out
        assert _status(path, new_id) == "active"
    else:  # Postgres takes back only the rows the apply landed
        assert ok, out
        assert _status(path, new_id) is None and _status(path, TARGET) == "active"


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_rollback_that_would_change_nothing_is_refused(folders) -> None:
    path = folders[0]
    ts, new_id = _applied(path, TARGET, "alpha")
    state_path = os.path.join(path, "intelligence", "applied", ts, STATE_FILE)
    with open(state_path, encoding="utf-8") as handle:
        state = json.load(handle)
    with open(state_path, "w", encoding="utf-8") as handle:
        json.dump({**state, "changed": False}, handle)
    before = _rows(path)
    ok, out = _rollback(path, ts)
    assert not ok and "would change nothing" in out, out
    os.remove(state_path)  # a snapshot taken before 5.0.4 does not say what its apply wrote
    ok, out = _rollback(path, ts)
    assert not ok and STATE_FILE in out, out
    assert _rows(path) == before and _status(path, new_id) == "active"


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_two_applies_in_one_second_get_two_snapshots_and_roll_back_apart(folders, monkeypatch) -> None:
    frozen = datetime.datetime(2026, 12, 4, 12, 0, 0, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(apply_engine, "_utc_now", lambda: frozen)
    path_a, path_b = folders if len(folders) == 2 else (folders[0], folders[0])
    ts_a, first = _applied(path_a, TARGET, "alpha")
    ts_b, second = _applied(path_b, OTHER, "bravo")
    assert (ts_a, ts_b) == ("20261204-120000", "20261204-120000-2")
    if len(folders) == 2:
        import psycopg

        from mind_mem.rollback_rows import _postgres_target

        schema = _postgres_target(get_block_store(path_a))._schema
        with psycopg.connect(os.environ["MIND_MEM_TEST_PG_DSN"]) as conn:
            snaps = [r[0] for r in conn.execute(f"SELECT snap_id FROM {schema}.snapshots ORDER BY snap_id").fetchall()]
        assert snaps == [ts_a, ts_b], "one snapshot replaced the other"
    if len(folders) == 1:  # one Markdown file holds both: the older apply goes back only after the later one
        ok, out = _rollback(path_a, ts_a)
        assert not ok and "changed after this apply" in out, out
        assert _rollback(path_b, ts_b)[0] and _status(path_b, second) is None and _status(path_b, OTHER) == "active"
    ok, out = _rollback(path_a, ts_a)
    assert ok, out
    assert _status(path_a, first) is None and _status(path_a, TARGET) == "active"
    if len(folders) == 2:  # Postgres: the other folder's apply stands
        assert _status(path_b, second) == "active" and _status(path_b, OTHER) == "superseded"


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_a_rollback_waits_for_a_running_apply_and_then_refuses(folders, monkeypatch) -> None:
    from mind_mem import apply_state
    from mind_mem.mind_filelock import FileLock

    path = folders[0]
    ts, new_id = _applied(path, TARGET, "alpha")
    monkeypatch.setattr(apply_state, "ROLLBACK_LOCK_WAIT", 0.5)
    with FileLock(apply_engine._get_workspace_lock_path(os.path.realpath(path)), timeout=5.0):  # an apply is running
        ok, out = _rollback(path, ts)
    assert not ok and "an apply holds the lock" in out, out
    assert _status(path, new_id) == "active"


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_the_mcp_door_rolls_back_a_snapshot_id_with_a_suffix(folders, monkeypatch) -> None:
    """Two applies in one second: the MCP ``rollback_proposal`` door takes the ``<ts>-2`` id of the second one."""
    import asyncio

    from mind_mem.mcp.server import mcp

    frozen = datetime.datetime(2026, 12, 4, 12, 0, 0, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(apply_engine, "_utc_now", lambda: frozen)
    path = folders[0]
    _ts_a, first = _applied(path, TARGET, "alpha")
    ts_b, second = _applied(path, OTHER, "bravo")
    assert ts_b == "20261204-120000-2"
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    door = {tool.name: tool.fn for tool in asyncio.run(mcp.list_tools())}["rollback_proposal"]
    refused = json.loads(door("20261204-120000-100", "operator rollback through the MCP door"))
    assert "Invalid receipt timestamp" in refused.get("error", ""), refused
    reply = json.loads(door(ts_b, "operator rollback through the MCP door"))
    assert reply.get("status") == "rolled_back", reply
    assert _status(path, second) is None and _status(path, OTHER) == "active"
    assert _status(path, first) == "active" and _status(path, TARGET) == "superseded"

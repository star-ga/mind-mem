# Copyright 2026 STARGA, Inc.
"""Operator steps and reply paths of the 5.0.4 undo: busy undo and replay, the delete door, and the reply texts.

* B30: a busy undo, door writes after it, then ``mm apply-undo`` in a
  new process; the doors' legs and the retry leg each must have run.
* the next apply's replay completes a pending undo and sets the
  receipt and the proposal to ``rolled_back``.
* ``wal-status`` names a journal with no readable header and shows the
  plan of a readable one; ``wal-resolve <journal> --keep-live`` closes it.
* a record the apply removed is kept and named, never put back blind.
* the MCP Markdown delete and the HTTP delete are compare-and-set.
* an apply on the sharded store is refused before any change.
* a keep-live resolve that finds its journal already settled refuses and keeps the resolved journal.
The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import threading

import pytest
from test_undo_journal_crash_points import _env, _stage
from write_class.harness import RECORDS, door, lineage, make_workspace

from mind_mem import apply_engine, record_undo, undo_journal, wal_resolve
from mind_mem.storage import get_block_store

# approve_apply refuses self-approval: these tests approve as a named reviewer.
pytestmark = pytest.mark.usefixtures("reviewer_identity")

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
R1, R2, OTHER = RECORDS[0], RECORDS[1], RECORDS[3]


@pytest.fixture(params=["markdown", "postgres"])
def ws(request, tmp_path, monkeypatch):
    if request.param == "postgres" and not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path, schema = make_workspace(str(tmp_path), request.param, 62, _DSN)
    yield path
    if schema:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


@contextlib.contextmanager
def _undo_window_held(path: str):
    """Hold what the undo window needs: the corpus file lock (Markdown) or the write gate (Postgres)."""
    from mind_mem.apply_undo import _target
    from mind_mem.mind_filelock import FileLock

    target = _target(path)
    if target is not None:
        import psycopg

        from mind_mem.rollback_rows import write_gate_key

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (write_gate_key(target._schema),))
            yield
        return
    held, done = threading.Event(), threading.Event()

    def hold() -> None:
        with FileLock(os.path.realpath(os.path.join(path, "decisions", "DECISIONS.md"))):
            held.set()
            done.wait(60)

    threading.Thread(target=hold, daemon=True).start()
    assert held.wait(30)
    try:
        yield
    finally:
        done.set()


def _busy_failed_apply(path: str, monkeypatch) -> tuple[str, str]:
    """An apply whose post-check fails while another holder blocks its undo; returns ``(proposal id, snapshot id)``."""
    pid, stack, calls = _stage(path), contextlib.ExitStack(), []
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 0.5)

    def checks(_ws: str) -> tuple[bool, list[str]]:
        calls.append(_ws)
        if len(calls) == 2:
            stack.enter_context(_undo_window_held(path))
            return False, ["FAIL: planted post-check failure"]
        return True, ["ok"]

    monkeypatch.setattr(apply_engine, "check_preconditions", checks)
    with stack, contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(path, pid)
    assert not ok and "undo did NOT run" in message, message
    monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 30.0)
    return pid, message.split("mm apply-undo ", 1)[1].split("`", 1)[0].split(" ")[-1]


def _status(path: str, pid: str) -> str:
    return str((apply_engine.find_proposal(path, pid)[0] or {}).get("Status", "")).strip()


def _receipt(path: str, snap: str) -> str:
    with open(os.path.join(path, "intelligence", "applied", snap, "APPLY_RECEIPT.md"), encoding="utf-8") as handle:
        return handle.read()


def test_busy_retry_through_mm_apply_undo_keeps_door_writes_and_reports_back(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    legs = [door((ws, "cas", R1, "door-t")), door((ws, "cas", OTHER, "door-o"))]  # B30: T is in the apply, O is not
    assert all(leg["ack"] for leg in legs), legs  # the door legs ran
    code = "import sys; from mind_mem import mm_cli; sys.exit(mm_cli.main(['apply-undo', sys.argv[1], sys.argv[2]]))"
    run = {"env": _env(), "capture_output": True, "text": True, "encoding": "utf-8", "timeout": 120}
    retry = subprocess.run([sys.executable, "-c", code, ws, snap], **run)
    assert retry.returncode == 0 and f"undo of {snap} done" in retry.stdout, retry.stdout + retry.stderr[-1500:]  # the retry leg ran
    assert R1 in retry.stdout.split("kept", 1)[-1], retry.stdout  # T is named
    store = get_block_store(ws)
    assert "door-t" in lineage(store.get_by_id(R1)) and "door-o" in lineage(store.get_by_id(OTHER))
    assert "c2" not in lineage(store.get_by_id(R2)), "the retry did not undo the apply's write of R2"
    assert _status(ws, pid) == "rolled_back" and "rolled_back" in _receipt(ws, snap)  # through the retry


def test_the_next_apply_completes_a_pending_undo_and_reports_back(ws, monkeypatch) -> None:
    pid, snap = _busy_failed_apply(ws, monkeypatch)
    assert _status(ws, pid) == "deferred" and "restore_pending" in _receipt(ws, snap)
    nxt = apply_engine.stage_supersede_decision(ws, target=RECORDS[2], statement="The next apply.", rationale="a next apply", tags=["x"])
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply_engine.apply_proposal(ws, nxt["ProposalId"])[0]
    assert undo_journal.pending(ws) == [], "the next apply's replay did not settle the pending undo"
    assert _status(ws, pid) == "rolled_back", "the replay completed the undo but the proposal still says deferred"
    assert _receipt(ws, snap).rstrip().endswith("rolled_back") or "Status: rolled_back" in _receipt(ws, snap)


def test_wal_status_names_every_journal_and_keep_live_closes_one(ws, monkeypatch) -> None:
    _pid, snap = _busy_failed_apply(ws, monkeypatch)
    folder = os.path.join(ws, ".mind-mem-wal")
    with open(os.path.join(folder, "torn.undo.jsonl"), "w", encoding="utf-8") as handle:
        handle.write('{"k": "status", "status": "running"}\n')  # no header line
    rows = {row["entry"]: row for row in wal_resolve.wal_status(ws) if row["kind"] == "undo_journal"}
    assert rows["torn.undo.jsonl"]["status"] == "unreadable", rows
    (pending,) = [row for name, row in rows.items() if name != "torn.undo.jsonl"]
    assert pending["snapshot"] == snap and pending["plan"].get(R1) == "restore", pending
    for name in rows:
        ok, message = wal_resolve.wal_resolve(ws, name, keep_live=True)
        assert ok, message
    assert undo_journal.pending(ws) == [] and "c1" in lineage(get_block_store(ws).get_by_id(R1)), "keep-live wrote a record"
    assert sorted(os.listdir(os.path.join(folder, "resolved"))) == sorted(rows)


def test_a_record_the_apply_removed_is_kept_and_named(ws) -> None:
    from test_write_class_regressions import _stand_in_apply

    from mind_mem.apply_undo import _target
    from mind_mem.block_cas import delete_unchanged, door_read

    def remove() -> None:
        from mind_mem.governance_gate import get_gate

        store = get_block_store(ws)
        with get_gate(ws).admit_delete(R2, rationale="an apply op removes it", actor="apply_engine"):
            assert delete_unchanged(store, {R2: door_read(store, R2)}).removed == (R2,)

    journal = _stand_in_apply(ws, "20261205-000808", [remove])
    result = record_undo.undo_records(ws, journal, record_undo.BEST_EFFORT, target=_target(ws))
    assert result.kept[R2] == "absent_wid_unknown" and result.restored == (), result
    assert set(result.kept) - {R2} <= {f"decisions/DECISIONS.md (text after {R2})"}, result  # its separator went with it: named
    assert get_block_store(ws).get_by_id(R2) is None, "the undo put back a record whose removal it cannot attribute"


def test_an_apply_on_the_sharded_store_is_refused_before_any_change() -> None:
    from mind_mem.rollback_rows import run_apply
    from mind_mem.storage.sharded_pg import ShardedPostgresBlockStore

    ran: list[int] = []
    sharded = ShardedPostgresBlockStore.__new__(ShardedPostgresBlockStore)
    wrapper = type("Encrypted", (), {"_inner": sharded})()
    for store in (sharded, wrapper):
        ok, message = run_apply(store, lambda: ran.append(1) or (True, "ran"))
        assert not ok and "sharded store has no apply lock" in message and ran == [], message


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_mcp_markdown_delete_is_compare_and_set(ws, monkeypatch) -> None:
    from mind_mem import block_cas
    from mind_mem.governance_gate import get_gate
    from mind_mem.mcp.tools import memory_ops

    target = os.path.join(ws, "decisions", "DECISIONS.md")
    monkeypatch.setattr(block_cas, "door_read", lambda store, bid: "0" * 32)  # the door read an older record
    with get_gate(ws).admit_delete(R1, rationale="delete-test", actor="mcp-test") as receipt:
        reply = memory_ops._delete_from_corpus(ws, R1, target, receipt)
    assert "changed after it was read" in reply and get_block_store(ws).get_by_id(R1) is not None, reply
    monkeypatch.undo()
    with get_gate(ws).admit_delete(R1, rationale="delete-test", actor="mcp-test") as receipt:
        assert '"deleted"' in memory_ops._delete_from_corpus(ws, R1, target, receipt)
    assert get_block_store(ws).get_by_id(R1) is None


def test_http_delete_takes_if_match_from_the_listed_etag(ws) -> None:
    from mind_mem import http_transport

    etag = http_transport._summarise(get_block_store(ws).get_by_id(R1))["etag"]
    assert door((ws, "cas", R1, "door-after-the-list"))["ack"]  # the client's etag is now stale
    token = http_transport._IF_MATCH.set(f'"{etag}"')
    try:
        status, body = http_transport._handle_delete_memory(ws, R1)
    finally:
        http_transport._IF_MATCH.reset(token)
    assert status == 409 and body.get("id") == R1, (status, body)
    assert "door-after-the-list" in lineage(get_block_store(ws).get_by_id(R1))
    fresh = http_transport._summarise(get_block_store(ws).get_by_id(R1))["etag"]
    token = http_transport._IF_MATCH.set(fresh)
    try:
        assert http_transport._handle_delete_memory(ws, R1)[0] == 200
    finally:
        http_transport._IF_MATCH.reset(token)


def test_a_keep_live_resolve_of_a_journal_another_step_settled_keeps_the_resolved_journal(tmp_path) -> None:
    ws = str(tmp_path)
    path = undo_journal.journal_path(ws, "tok1")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write('{"k": "header", "snap_id": "s1", "ws": "."}\n{"k": "status", "status": "undo_pending"}\n')
    name = os.path.basename(path)
    assert wal_resolve.wal_resolve(ws, name, keep_live=True)[0] is True
    kept = os.path.join(os.path.dirname(path), "resolved", name, "journal.jsonl")
    with open(kept, encoding="utf-8") as handle:
        before = handle.read()
    # the race: the outer check saw the journal, another step settled it before this step took the locks
    ok, message = wal_resolve._locked(ws, lambda: wal_resolve._resolve_journal(ws, path))
    assert ok and message[0] is False and "no pending undo journal" in message[1], (ok, message)
    with open(kept, encoding="utf-8") as handle:
        assert handle.read() == before, "the second resolve overwrote the resolved journal with a stub"
    # a refused resolve writes nothing: no stub at the old path, nothing pending
    assert not os.path.exists(path), "the refused resolve left a file at the journal path"
    assert undo_journal.pending(ws) == [], undo_journal.pending(ws)

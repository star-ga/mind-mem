# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""The close of an undo and of an operator rollback, each with the scenario that once lost or hid a write.

* B2: a gap (text between records) that another writer changed after the
  apply wrote it is kept and named by the undo; the other writer's line
  survives (the keep-the-gap rule).
* a rollback refused at its write step (a row written with no
  write gate between its plan and its write) leaves no pending undo, says
  so, and the next replay writes nothing.
* a rollback that stops after its undo and before its receipt is named
  by ``mm record-integrity`` until ``mm apply-undo`` completes it; the
  receipt and the proposal then say ``rolled_back`` once. A receipt lock
  that another process holds during the rollback keeps the journal pending
  in the same way, and the next replay writes the receipt.
* the MCP ``delete_memory_item`` reply keeps its 5.0.3 keys,
  ``lines_removed`` included, now that it deletes through the store.
* after a correct rollback ``mm record-integrity`` finds nothing on
  Postgres too: the undo puts the row's times back with its content. This
  holds when no other writer wrote a row after the apply; a row another
  writer rewrote is kept and the survey still shows it as rewritten.
The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys

import pytest
from test_undo_journal_crash_points import _env, _mm, _stage
from test_undo_operator_steps import _DSN, R1, R2, _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from write_class.harness import lineage

from mind_mem import _fault_points, apply_engine, undo_journal, wal_resolve
from mind_mem.storage import get_block_store

# approve_apply refuses self-approval: these tests approve as a named reviewer.
pytestmark = pytest.mark.usefixtures("reviewer_identity")

CORPUS = "decisions/DECISIONS.md"  # replies name files with / on every OS


def _committed(path: str, monkeypatch) -> tuple[str, str]:
    """Apply the three-op proposal of the crash-point tests (R1: c1, c3; R2: c2); returns ``(proposal id, snapshot id)``."""
    pid = _stage(path)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(path, pid)
    assert ok, message
    return pid, os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].split(";")[0].strip()))


def _rollback(path: str, snap: str) -> tuple[bool, str]:
    with contextlib.redirect_stdout(io.StringIO()) as out:
        ok = apply_engine.rollback(path, snap, reason="rollback close")
    return bool(ok), out.getvalue()


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_b2_a_gap_another_writer_changed_after_the_apply_is_kept_and_named(ws) -> None:
    from test_write_class_regressions import _stand_in_apply

    from mind_mem.block_store import _atomic_write
    from mind_mem.record_undo import BEST_EFFORT, undo_records

    corpus = os.path.join(ws, CORPUS)
    op = {"op": "insert_after_block", "file": CORPUS, "target": R1, "patch": "\n---\n\nNOTE free text the apply wrote"}
    journal = _stand_in_apply(ws, "20261205-009601", [lambda: apply_engine._op_insert_after_block(corpus, op)])
    with open(corpus, encoding="utf-8") as handle:
        text = handle.read()
    assert "NOTE free text the apply wrote\n" in text, "positive control: the apply wrote no gap text"
    door_line = "NOTE free text the apply wrote\nDOOR line another writer added\n"
    _atomic_write(corpus, text.replace("NOTE free text the apply wrote\n", door_line, 1))  # another writer, after the apply
    result = undo_records(ws, journal, BEST_EFFORT)
    with open(corpus, encoding="utf-8") as handle:
        after = handle.read()
    assert "DOOR line another writer added" in after, "the undo wrote over a gap another writer changed: a silent lost write"
    assert result.kept == {f"{CORPUS} (text after {R1})": "changed"}, result


@pytest.mark.parametrize("ws", ["postgres"], indirect=True)
def test_a_rollback_refused_at_its_write_leaves_no_pending_undo_and_the_next_replay_writes_nothing(ws, monkeypatch) -> None:
    import psycopg

    from mind_mem.apply_undo import _target

    pid, snap = _committed(ws, monkeypatch)
    schema = _target(ws)._schema

    def raw_sql(name: str) -> None:
        if name == "undo_plan":  # raw SQL holds no write gate (5.0.3 code, an operator's psql)
            with psycopg.connect(_DSN, autocommit=True) as conn:
                sql = f"UPDATE {schema}.blocks SET metadata = jsonb_set(metadata, '{{Rationale}}', '\"raw sql\"') WHERE id = %s"
                conn.execute(sql, (R1,))

    _fault_points.arm(raw_sql)
    try:
        ok, reply = _rollback(ws, snap)
    finally:
        _fault_points.arm(None)
    assert not ok and "no undo is pending" in reply and "stays pending" not in reply, reply  # the reply tells the truth
    assert undo_journal.pending(ws) == [], "a refused rollback left a pending undo"
    replay = _mm("wal-replay", ws)
    assert replay.returncode == 0 and "settled 0" in replay.stdout, replay.stdout + replay.stderr[-1500:]
    store = get_block_store(ws)
    assert {"c1", "c3"} <= set(lineage(store.get_by_id(R1))) and "c2" in lineage(store.get_by_id(R2)), "the replay did part of it"
    assert store.get_by_id(R1)["Rationale"] == "raw sql"
    assert _status(ws, pid) == "applied" and "rolled_back" not in _receipt(ws, snap)


def test_a_rollback_stopped_after_its_undo_is_named_until_apply_undo_completes_it(ws, monkeypatch) -> None:
    from mind_mem.record_integrity import _pending_writes

    pid, snap = _committed(ws, monkeypatch)

    class Stopped(Exception):
        """An in-process stand-in for a crash: the rollback's undo ran, its receipt was not written."""

    def stop(name: str) -> None:
        if name == "rollback_undone":
            raise Stopped(name)

    _fault_points.arm(stop)
    try:
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(Stopped):
            apply_engine.rollback(ws, snap, reason="rollback close")
    finally:
        _fault_points.arm(None)
    assert "c2" not in lineage(get_block_store(ws).get_by_id(R2)), "positive control: the rollback's undo did not run"
    assert _status(ws, pid) == "applied" and "rolled_back" not in _receipt(ws, snap)
    assert [row["kind"] for row in _pending_writes(ws)] == ["undo_journal"], "a rollback with no receipt is not named"
    ok, reply = wal_resolve.apply_undo(ws, snap)
    assert ok and f"rollback of {snap} completed" in reply, reply
    assert _receipt(ws, snap).count("RolledBack:") == 1 and _status(ws, pid) == "rolled_back"
    assert _pending_writes(ws) == [] and undo_journal.pending(ws) == []
    sealed, _why = undo_journal.load_sealed(os.path.join(ws, "intelligence", "applied", snap))
    assert sealed is not None and sealed.status == "rolled_back", sealed


def test_a_receipt_lock_held_by_another_process_keeps_the_rollback_pending_until_the_replay(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    receipt = os.path.join(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md")
    hold = "import sys\nfrom mind_mem.mind_filelock import FileLock\n"
    hold += "with FileLock(sys.argv[1], timeout=5):\n    print('held', flush=True)\n    sys.stdin.read()"  # held until stdin closes
    holder = subprocess.Popen(
        [sys.executable, "-c", hold, receipt], env=_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held", "positive control: the lock was not taken"
        with contextlib.redirect_stderr(io.StringIO()) as err:
            _rollback(ws, snap)
    finally:
        holder.communicate(timeout=60)
    assert "Could not acquire lock for rollback receipt" in err.getvalue(), err.getvalue()[-1500:]
    assert "c2" not in lineage(get_block_store(ws).get_by_id(R2)), "positive control: the rollback's undo did not run"
    assert "rolled_back" not in _receipt(ws, snap), "the receipt was written while another process held its lock"
    assert len(undo_journal.pending(ws)) == 1, "the journal closed while the receipt still says applied"
    integrity = _mm("record-integrity", ws)
    assert integrity.returncode == 1, "a rollback with no receipt line was reported clean: " + integrity.stdout[-1500:]
    replay = _mm("wal-replay", ws)
    assert replay.returncode == 0 and "settled 1" in replay.stdout, replay.stdout + replay.stderr[-1500:]
    assert "Result: rolled_back" in _receipt(ws, snap) and _receipt(ws, snap).count("RolledBack:") == 1
    assert _status(ws, pid) == "rolled_back" and undo_journal.pending(ws) == []
    assert _mm("record-integrity", ws).returncode == 0


def test_record_integrity_finds_nothing_after_a_correct_rollback(ws, monkeypatch) -> None:
    from mind_mem.apply_undo import _target
    from mind_mem.record_integrity import survey

    _pid, snap = _committed(ws, monkeypatch)
    if _target(ws) is not None:  # positive control: on Postgres the survey sees the apply's rewrites by their times
        rewritten = sorted(f["id"] for f in survey(ws)["findings"] if f["kind"] == "rewritten_after_create")
        assert rewritten == [R1, R2], rewritten
    ok, reply = _rollback(ws, snap)
    assert ok, reply
    integrity = _mm("record-integrity", ws)
    assert integrity.returncode == 0, integrity.stdout + integrity.stderr[-1500:]


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_mcp_delete_reply_keeps_its_5_0_3_keys(ws) -> None:
    import json

    from mind_mem.block_store import _locate_block_in_text
    from mind_mem.governance_gate import get_gate
    from mind_mem.mcp.tools import memory_ops

    target = os.path.join(ws, CORPUS)
    with open(target, encoding="utf-8") as handle:
        start, end, _text = _locate_block_in_text(handle.read(), R1)
    with get_gate(ws).admit_delete(R1, rationale="delete-test", actor="mcp-test") as receipt:
        reply = json.loads(memory_ops._delete_from_corpus(ws, R1, target, receipt))
    assert list(reply) == ["_schema_version", "status", "block_id", "file", "lines_removed", "admission"], reply
    assert reply["lines_removed"] == end - start > 1, (reply, start, end)  # the 5.0.3 count: the lines the record held

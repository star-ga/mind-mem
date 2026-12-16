# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "folders" fixture as its argument)
"""The undo journal rules, each with the scenario that lost or hid a write.

* the journal names files relative to the workspace, so a rollback in a
  copied folder changes only the copy; a path that leaves the workspace is
  never written and is named.
* text an apply writes between records goes back byte for byte.
* inside an apply, an unreadable live file stops the write.
* on Postgres a row written with no write gate between the undo's plan
  and its write is kept, and the undo stays pending.
* the undo of a sealed encrypted corpus reads through the decrypting
  reader, and one failing journal never blocks the replay of the others.
* Postgres ``create_block`` waits for the write gate.
* ``restore_snapshot`` runs under both apply locks.
The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import threading
import time

import pytest
from test_apply_rollback_rows import _DSN, folders  # noqa: F401  (a fixture)
from test_write_class_regressions import OTHER, TARGET, _apply_write, _get, _stand_in_apply

from mind_mem import _fault_points, apply_engine, undo_journal
from mind_mem.apply_undo import RestoreRefused, _target
from mind_mem.apply_writes import UnreadableBeforeImage
from mind_mem.backup_restore import WAL
from mind_mem.block_store import _atomic_write
from mind_mem.record_undo import BEST_EFFORT, OUTSIDE, UndoWindowBusy, undo_records
from mind_mem.rollback_rows import _APPLY

CORPUS = os.path.join("decisions", "DECISIONS.md")


def _bytes(path: str) -> bytes:
    with open(os.path.join(path, CORPUS), "rb") as handle:
        return handle.read()


def _stage_ops(ws: str, pid: str, ops: list[dict[str, str]]) -> str:
    """Append a staged proposal of *ops* (one line per field) to the proposals file; returns its id."""
    from mind_mem.apply_engine import compute_fingerprint

    fingerprint = compute_fingerprint({"Type": "edit", "TargetBlock": ops[0]["target"], "Ops": ops})
    lines = [f"[{pid}]", f"ProposalId: {pid}", "Type: edit", f"TargetBlock: {ops[0]['target']}", "Risk: low", "Status: staged"]
    lines += ["Evidence:", "- test evidence", "Rollback: undo journal", f"Fingerprint: {fingerprint}", "Ops:"]
    for op in ops:
        lines += [f"- op: {op['op']}"] + [f"  {k}: {v}" for k, v in op.items() if k != "op"]
    lines += ["FilesTouched:", f"- {CORPUS}", "Sources:", "- test evidence", "ProposedBy: test-proposer", "", "---", ""]
    with open(os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md"), "a", encoding="utf-8") as handle:
        handle.write("\n" + "\n".join(lines))
    return pid


def _apply(ws: str, pid: str, post_fails: bool, monkeypatch) -> tuple[bool, str]:
    calls: list[str] = []

    def checks(_ws: str) -> tuple[bool, list[str]]:
        calls.append(_ws)
        return (not post_fails or len(calls) == 1), ["test evidence checks"]

    monkeypatch.setattr(apply_engine, "check_preconditions", checks)
    with contextlib.redirect_stdout(io.StringIO()):
        return apply_engine.apply_proposal(ws, pid)


def _rollback(ws: str, message: str) -> bool:
    ts = os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].split(";")[0].strip()))
    with contextlib.redirect_stdout(io.StringIO()):
        return bool(apply_engine.rollback(ws, ts, reason="test evidence"))


GAP_OP = {"op": "insert_after_block", "file": CORPUS, "target": TARGET, "patch": "NOTE written by the apply, in no record"}


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
@pytest.mark.parametrize("post_fails", [True, False])
def test_text_an_apply_writes_between_records_goes_back_byte_for_byte(folders, post_fails, monkeypatch) -> None:
    path = folders[0]
    before = _bytes(path)
    ok, message = _apply(path, _stage_ops(path, "P-20261205-602", [GAP_OP]), post_fails, monkeypatch)
    assert ok is not post_fails, message
    if not post_fails:
        assert b"NOTE written by the apply" in _bytes(path)
        assert _rollback(path, message)
    assert _bytes(path) == before, "the undo left text the apply wrote outside every record"


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_a_rollback_in_a_copied_folder_changes_only_the_copy(folders, tmp_path, monkeypatch) -> None:
    original = folders[0]
    ok, message = _apply(original, _stage_ops(original, "P-20261205-601", [GAP_OP]), False, monkeypatch)
    assert ok, message
    applied = _bytes(original)
    copy = str(tmp_path / "copy")
    shutil.copytree(original, copy, symlinks=True)
    assert _rollback(copy, message), "the rollback in the copied folder was refused"
    assert _bytes(original) == applied, "a rollback in a copied folder wrote the original folder"
    assert b"NOTE written by the apply" not in _bytes(copy)


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_a_journal_path_that_leaves_the_workspace_is_never_written_and_is_named(folders, tmp_path) -> None:
    from dataclasses import replace

    path = folders[0]
    outside = str(tmp_path / "elsewhere")
    shutil.copytree(path, outside)
    journal = _stand_in_apply(path, "20261205-000601", [_apply_write(path, TARGET, Rationale="the apply's text")])
    rel = os.path.relpath(os.path.join(outside, CORPUS), path)
    assert rel.startswith(".."), rel
    escaped = replace(journal, records={(rel, bid): replace(rec, where=rel) for (_w, bid), rec in journal.records.items()})
    kept = _bytes(outside)
    result = undo_records(path, escaped, BEST_EFFORT)
    assert result.kept == {TARGET: OUTSIDE} and result.restored == (), result
    assert _bytes(outside) == kept, "the undo wrote a file outside its workspace"


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_an_unreadable_live_file_stops_an_apply_write(folders) -> None:
    path = folders[0]
    target = os.path.join(path, CORPUS)
    with open(target, "ab") as handle:
        handle.write(b"\x97 not UTF-8\n")
    raw = _bytes(path)
    token = _APPLY.set({"ws": path, "snap_id": "20261205-000603"})
    try:
        undo_journal.open_journal(path, "20261205-000603")
        undo_journal.begin_op(0)
        with pytest.raises(UnreadableBeforeImage):
            _atomic_write(target, "[D-20261201-001]\nStatement: written over a file the capture could not read\n")
        undo_journal.end_op()
    finally:
        _APPLY.reset(token)
    assert _bytes(path) == raw, "the write ran with no before-image"
    _atomic_write(target, raw.decode("utf-8", "replace"))  # outside an apply the write runs, as documented


@pytest.mark.parametrize("folders", ["postgres"], indirect=True)
def test_a_row_written_with_no_gate_between_plan_and_write_is_kept(folders) -> None:
    import psycopg

    path = folders[0]
    journal = _stand_in_apply(path, "20261205-000604", [_apply_write(path, TARGET, Rationale="the apply's text")])
    schema = _target(path)._schema

    def raw_sql(name: str) -> None:
        if name == "undo_plan":  # raw SQL holds no write gate (5.0.3 code, an operator's psql)
            with psycopg.connect(_DSN, autocommit=True) as conn:
                sql = f"UPDATE {schema}.blocks SET metadata = jsonb_set(metadata, '{{Rationale}}', '\"raw sql\"') WHERE id = %s"
                conn.execute(sql, (TARGET,))

    _fault_points.arm(raw_sql)
    try:
        with pytest.raises(UndoWindowBusy):
            undo_records(path, journal, BEST_EFFORT, target=_target(path))
    finally:
        _fault_points.arm(None)
    assert _get(path, TARGET)["Rationale"] == "raw sql", "the undo wrote over a row it did not plan"
    retry = undo_records(path, journal, BEST_EFFORT, target=_target(path))
    assert retry.kept == {TARGET: "changed"} and _get(path, TARGET)["Rationale"] == "raw sql", retry


@pytest.mark.parametrize("folders", ["postgres"], indirect=True)
def test_postgres_create_block_waits_for_the_write_gate(folders) -> None:
    import psycopg

    from mind_mem.block_create import create_block
    from mind_mem.governance_gate import get_gate
    from mind_mem.rollback_rows import write_gate_key
    from mind_mem.storage import get_block_store

    path = folders[0]
    held = psycopg.connect(_DSN, autocommit=True)
    held.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (write_gate_key(_target(path)._schema),))
    threading.Timer(1.5, held.close).start()  # the undo window ends: its session lock goes with the connection
    start = time.monotonic()
    with get_gate(path).admit_proposal(proposal_id="CREATE", content="[]", actor="door"):
        create_block(get_block_store(path), {"_id": "D-20261205-606", "Statement": "made during an undo window", "Status": "active"})
    assert time.monotonic() - start >= 1.0, "create_block wrote while an undo held the write gate"


def _pending_journal(path: str, snap: str) -> str:
    """The pending undo of a failed stand-in apply; its header names a proposal on file, as every apply's does."""
    import json

    from test_undo_journal_crash_points import _stage

    journal = _stand_in_apply(path, snap, [_apply_write(path, TARGET, Rationale="the apply's text")])
    os.makedirs(os.path.join(path, "intelligence", "applied", snap), exist_ok=True)
    pid = _stage(path)
    proposal, source = apply_engine.find_proposal(path, pid)
    assert proposal is not None, "positive control: the stand-in proposal is not on file"
    apply_engine.write_receipt(os.path.join(path, "intelligence", "applied", snap), proposal, snap, ["ok"])  # before any op, as an apply
    with open(journal.path, encoding="utf-8") as handle:
        lines = handle.read().splitlines(keepends=True)
    lines[0] = json.dumps({**json.loads(lines[0]), "proposal_id": pid, "source_file": os.path.realpath(source)}) + "\n"
    with open(journal.path, "w", encoding="utf-8") as handle:
        handle.write("".join(lines))
    undo_journal.set_status(journal.path, undo_journal.UNDO_PENDING)
    return journal.path


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_restore_snapshot_takes_the_apply_locks_and_a_second_retry_leaves_no_headless_journal(folders, monkeypatch) -> None:
    from mind_mem import apply_state
    from mind_mem.mind_filelock import FileLock

    path = folders[0]
    snap = "20261205-000611"
    _pending_journal(path, snap)
    snap_dir = os.path.join(path, "intelligence", "applied", snap)
    monkeypatch.setattr(apply_state, "ROLLBACK_LOCK_WAIT", 0.5)
    holding, done = threading.Event(), threading.Event()

    def hold() -> None:
        with FileLock(apply_engine._get_workspace_lock_path(os.path.realpath(path))):
            holding.set()
            done.wait(30)

    threading.Thread(target=hold, daemon=True).start()
    assert holding.wait(30)
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(RestoreRefused):
        apply_engine.restore_snapshot(path, snap_dir)  # an apply holds the lock: refused, nothing undone
    done.set()
    assert _get(path, TARGET)["Rationale"] == "the apply's text"
    errors: list[BaseException] = []

    def retry() -> None:
        try:
            apply_engine.restore_snapshot(path, snap_dir)
        except RestoreRefused as exc:
            errors.append(exc)

    monkeypatch.setattr(apply_state, "ROLLBACK_LOCK_WAIT", 30.0)
    with contextlib.redirect_stdout(io.StringIO()):
        threads = [threading.Thread(target=retry) for _ in range(2)]
        [t.start() for t in threads]
        [t.join(60) for t in threads]
    assert len(errors) == 1, errors
    assert _get(path, TARGET)["Rationale"] != "the apply's text"
    assert undo_journal.pending(path) == [], [open(p, encoding="utf-8").read()[:200] for p in undo_journal.pending(path)]


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_one_failing_journal_is_named_and_never_blocks_the_others(folders) -> None:
    from mind_mem.record_integrity import _pending_writes

    path = folders[0]
    bad = _pending_journal(path, "20261205-000301")
    with open(bad, "a", encoding="utf-8") as handle:  # its file holds bytes that are not UTF-8: its undo cannot read it
        handle.write('{"k": "file", "where": "decisions/BROKEN.md", "created": false, "trail": 1}\n')
        handle.write('{"k": "cap", "where": "decisions/BROKEN.md", "id": "D-20261201-009", "first": true, "before": "x",')
        handle.write(' "before_wid": "", "wrote": "y", "wrote_wid": "w"}\n')
    with open(os.path.join(path, "decisions", "BROKEN.md"), "wb") as handle:
        handle.write(b"[D-20261201-009]\n\x97\n")
    good_snap = "20261205-000302"
    token = _APPLY.set({"ws": path, "snap_id": good_snap})
    _APPLY.reset(token)
    good = _stand_in_apply(path, good_snap, [_apply_write(path, OTHER, Rationale="the second apply's text")])
    os.makedirs(os.path.join(path, "intelligence", "applied", good_snap))
    undo_journal.set_status(good.path, undo_journal.UNDO_PENDING)
    assert WAL(path).replay() == 1, "the failing journal blocked the replay of the next one"
    assert _get(path, OTHER)["Rationale"] != "the second apply's text"
    named = [row["entry"] for row in _pending_writes(path)]
    assert named == [os.path.basename(bad)], named

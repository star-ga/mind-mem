# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""The retry and the replay of a crashed operator rollback: all or none first, best effort only with proof of a landed write.

The rollback reopens its journal with the ``done`` ids of its plan, then
writes a first-write marker (fsynced) immediately before its first write.
A retry (``mm apply-undo``) or a replay (``mm wal-replay``) of the reopened
journal plans all or none first. When that is refused, it runs best effort
only when the marker is in the journal AND a record that was not ``done``
at the rollback's plan is ``done`` now (a write of the rollback landed).
Otherwise the rollback is refused: nothing changes, the sealed state stays
``committed``, the receipt and the proposal stay as they were, no journal
stays pending, and the reply names the moved records.

Each crash is an in-process stand-in (an exception at a named fault point).
The Postgres leg reads ``MIND_MEM_TEST_PG_DSN`` and skips without it.
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest
from test_undo_journal_crash_points import TASK, TASKS, _stage
from test_undo_operator_steps import R1, R2, _receipt, _status, ws  # noqa: F401  (ws is a fixture)
from test_undo_rollback_close import CORPUS, _committed
from write_class.harness import door, lineage

from mind_mem import _fault_points, apply_engine, apply_undo, undo_journal, undo_journal_pg, wal_resolve
from mind_mem.apply_engine import compute_fingerprint
from mind_mem.storage import get_block_store

NEW = "D-20261205-450"


class Crash(Exception):
    """An in-process stand-in for a crash at a named fault point."""


def _crash_rollback(ws: str, snap: str, point: str) -> None:
    """Run the operator rollback of *snap* and stop it at the first *point*."""

    def stop(name: str) -> None:
        if name == point:
            raise Crash(name)

    _fault_points.arm(stop)
    try:
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(Crash):
            apply_engine.rollback(ws, snap, reason="replay rule")
    finally:
        _fault_points.arm(None)
    assert [undo_journal.load(p).status for p in undo_journal.pending(ws)] == ["undo_pending"], "positive control: no reopened journal"


def _settle(ws: str, snap: str, how: str) -> tuple[bool, str]:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return wal_resolve.apply_undo(ws, snap) if how == "apply-undo" else wal_resolve.wal_replay(ws)


def _files(ws: str) -> dict[str, bytes]:
    out = {}
    for rel in (CORPUS, TASKS):
        with open(os.path.join(ws, rel), "rb") as handle:
            out[rel] = handle.read()
    return out


def _sealed(ws: str, snap: str) -> str:
    return undo_journal.load_sealed(os.path.join(ws, "intelligence", "applied", snap))[0].status


def _assert_refused(ws: str, snap: str, pid: str, how: str, moved: str) -> None:
    before = _files(ws)
    ok, reply = _settle(ws, snap, how)
    assert ok is False and moved in reply and "refused" in reply, reply
    assert _files(ws) == before, "the refused rollback changed a file"
    assert _sealed(ws, snap) == "committed", "the sealed state of a refused rollback is not committed"
    assert "RolledBack:" not in _receipt(ws, snap) and _status(ws, pid) == "applied"
    assert undo_journal.pending(ws) == [], "the refused rollback left a pending journal"
    ok, reply = _settle(ws, snap, "wal-replay")
    assert ok and "nothing is pending" in reply, "the refusal stays pending: " + reply


def _stage_create(ws: str) -> str:
    """One proposal: create the record NEW (an append) and append a lineage item to R2; returns its id."""
    pid = "P-20261205-778"
    patch = "\n".join(
        [f"[{NEW}]", "Statement: a record the apply creates.", "Date: 2026-12-05", "Status: active", "Type: decision"]
        + ["Scope: global", "Rationale: seed", "Supersedes: none", "Tags: seed", "Sources:", "- seed"]
    )
    ops = [{"op": "append_block", "file": CORPUS, "patch": patch}]
    ops.append({"op": "append_list_item", "file": CORPUS, "target": R2, "list": "Lineage", "item": "n2"})
    fingerprint = compute_fingerprint({"Type": "edit", "TargetBlock": R2, "Ops": ops})
    lines = [f"[{pid}]", f"ProposalId: {pid}", "Type: edit", f"TargetBlock: {R2}", "Risk: low", "Status: staged", "Evidence:"]
    lines += ["- replay rule", "Rollback: undo journal", "ProposedBy: test-proposer", f"Fingerprint: {fingerprint}", "Ops:"]
    lines += ["- op: append_block", f"  file: {CORPUS}", "  patch: |", *(f"    {line}" for line in patch.splitlines())]
    lines += ["- op: append_list_item", f"  file: {CORPUS}", f"  target: {R2}", "  list: Lineage", "  item: n2"]
    lines += ["FilesTouched:", f"- {CORPUS}", "Sources:", "- replay rule", "", "---", ""]
    with open(os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md"), "a", encoding="utf-8") as handle:
        handle.write("\n" + "\n".join(lines))
    return pid


def _commit(ws: str, pid: str, monkeypatch) -> str:
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws, pid)
    assert ok, message
    return os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].split(";")[0].strip()))


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_crash_after_reopen_then_a_moved_record_is_refused(ws, how, monkeypatch) -> None:
    """Oracle (a): no write landed (no marker); a door moved R2; the retry and the replay refuse and change nothing."""
    pid, snap = _committed(ws, monkeypatch)
    _crash_rollback(ws, snap, "rollback_reopened")
    assert door((ws, "cas", R2, "moved"))["ack"]
    _assert_refused(ws, snap, pid, how, R2)
    assert {"c1", "c3"} <= set(lineage(get_block_store(ws).get_by_id(R1))), "the apply's write of R1 was undone"


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown", "postgres"], indirect=True)
def test_a_crash_after_the_marker_and_before_the_first_write_then_a_moved_record_is_refused(ws, how, monkeypatch) -> None:
    """Oracle (b), and (f) on Postgres: the marker is there but no write landed; the marker alone is not proof."""
    pid, snap = _committed(ws, monkeypatch)
    _crash_rollback(ws, snap, "undo_marked")
    journal = undo_journal.load(undo_journal.pending(ws)[0])
    assert journal.first_write, "positive control: the marker was not written before the crash point"
    assert door((ws, "cas", R2, "moved"))["ack"]
    _assert_refused(ws, snap, pid, how, R2)
    assert {"c1", "c3"} <= set(lineage(get_block_store(ws).get_by_id(R1)))


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_crash_after_reopen_with_no_move_completes_the_full_rollback(ws, how, monkeypatch) -> None:
    """Oracle (c): nothing moved; all or none runs and completes the rollback."""
    pid, snap = _committed(ws, monkeypatch)
    _crash_rollback(ws, snap, "rollback_reopened")
    ok, reply = _settle(ws, snap, how)
    assert ok, reply
    store = get_block_store(ws)
    assert not {"c1", "c3"} & set(lineage(store.get_by_id(R1))) and "c2" not in lineage(store.get_by_id(R2))
    assert _sealed(ws, snap) == "rolled_back" and _status(ws, pid) == "rolled_back"
    assert _receipt(ws, snap).count("RolledBack:") == 1 and undo_journal.pending(ws) == []


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_crash_after_the_first_file_then_a_moved_record_runs_best_effort_and_names_it(ws, how, monkeypatch) -> None:
    """Oracle (d): the first file was replaced (marker and a newly done record); the moved record is kept and named."""
    from mind_mem.block_create import create_block
    from mind_mem.governance_gate import get_gate

    with get_gate(ws).admit_proposal(proposal_id="SEED-T", content="[]", actor="seed"):
        create_block(get_block_store(ws), {"_id": TASK, "Title": "a task", "Status": "open", "Date": "2026-12-05", "Lineage": ["seed-t"]})
    pid = _stage(ws, ((CORPUS, R1, "k1"), (TASKS, TASK, "k2")))
    snap = _commit(ws, pid, monkeypatch)
    _crash_rollback(ws, snap, "after_replace")
    store = get_block_store(ws)
    assert "k1" not in lineage(store.get_by_id(R1)) and "k2" in lineage(store.get_by_id(TASK)), "positive control: not between files"
    assert door((ws, "cas", TASK, "moved"))["ack"]
    ok, reply = _settle(ws, snap, how)
    assert ok and TASK in reply, reply
    assert f"kept, because another writer wrote them: {TASK}" in _receipt(ws, snap), _receipt(ws, snap)[-1500:]
    assert "moved" in lineage(get_block_store(ws).get_by_id(TASK)) and _sealed(ws, snap) == "rolled_back"
    assert _status(ws, pid) == "rolled_back" and undo_journal.pending(ws) == []


@pytest.mark.parametrize("how", ["apply-undo", "wal-replay"])
@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_door_delete_of_a_created_record_and_a_moved_record_are_refused(ws, how, monkeypatch) -> None:
    """Oracle (e): no marker; a door deletes the created NEW (now done) and moves R2: refused, not best effort."""
    pid = _stage_create(ws)
    snap = _commit(ws, pid, monkeypatch)
    assert get_block_store(ws).get_by_id(NEW) is not None, "positive control: the apply did not create the record"
    _crash_rollback(ws, snap, "rollback_reopened")
    assert door((ws, "delete", NEW, ""))["ack"] and door((ws, "cas", R2, "moved"))["ack"]
    _assert_refused(ws, snap, pid, how, R2)
    assert "n2" in lineage(get_block_store(ws).get_by_id(R2))


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_a_record_done_at_the_rollback_plan_is_no_proof_of_a_landed_write(ws, monkeypatch) -> None:
    """The plan's ``done`` ids are in the header: a record a door undid before the rollback does not unlock best effort."""
    pid = _stage_create(ws)
    snap = _commit(ws, pid, monkeypatch)
    assert door((ws, "delete", NEW, ""))["ack"], "positive control: the door did not delete the created record"
    _crash_rollback(ws, snap, "undo_marked")
    journal = undo_journal.load(undo_journal.pending(ws)[0])
    assert NEW in journal.header.get("done", []) and journal.first_write, journal.header
    assert door((ws, "cas", R2, "moved"))["ack"]
    _assert_refused(ws, snap, pid, "apply-undo", R2)


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_marker_is_written_before_the_first_write_of_the_rollback(ws, monkeypatch) -> None:
    pid, snap = _committed(ws, monkeypatch)
    _crash_rollback(ws, snap, "after_replace")
    journal = undo_journal.load(undo_journal.pending(ws)[0])
    assert journal.first_write, "a write of the rollback landed with no marker in its journal"
    assert "c1" not in lineage(get_block_store(ws).get_by_id(R1)) and _status(ws, pid) == "applied"


@pytest.mark.parametrize("ws", ["markdown"], indirect=True)
def test_the_close_of_a_rollback_writes_the_postgres_apply_status(ws, monkeypatch) -> None:
    """The one transition that skipped it: the close of a rollback sets ``apply_status`` to ``rolled_back``."""
    _pid, snap = _committed(ws, monkeypatch)
    calls: list[tuple[object, str, str]] = []

    def at(name: str) -> None:  # after the undo ran: the close sees a Postgres target
        if name == "rollback_undone":
            monkeypatch.setattr(apply_undo, "_target", lambda _ws: "pg-target")
            monkeypatch.setattr(undo_journal_pg, "set_status", lambda target, sid, status: calls.append((target, sid, status)))

    _fault_points.arm(at)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ok = apply_engine.rollback(ws, snap, reason="pg status")
    finally:
        _fault_points.arm(None)
    assert ok and calls == [("pg-target", snap, "rolled_back")], calls


def test_a_second_encrypt_of_a_sealed_file_is_a_no_op(tmp_path, monkeypatch) -> None:
    """``unsealed`` seals again in ``finally``, also after a failed unseal: that encrypt of a sealed file changes nothing."""
    from write_class.harness import PASSPHRASE, make_workspace

    from mind_mem.rollback_window import _encryption_of, unsealed

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws, _schema = make_workspace(str(tmp_path), "encrypted", 9, "")
    em, corpus = _encryption_of(ws), os.path.join(ws, CORPUS)
    em.encrypt_file(corpus)
    with open(corpus, "rb") as handle:
        sealed = handle.read()
    assert em.is_encrypted(corpus), "positive control: nothing was sealed"
    em.encrypt_file(corpus)
    with open(corpus, "rb") as handle:
        assert handle.read() == sealed, "a second encrypt changed a sealed file"

    def fails(self, path: str) -> None:
        raise OSError("planted: the unseal failed")

    monkeypatch.setattr(type(em), "decrypt_file_in_place", fails)
    with pytest.raises(OSError, match="planted"), unsealed(ws, [corpus]):
        pass
    with open(corpus, "rb") as handle:
        assert handle.read() == sealed, "the seal after a failed unseal changed the file"

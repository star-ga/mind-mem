# Copyright 2026 STARGA, Inc.
"""Every named crash point of the apply and its undo, on both stores, settled by ``mm wal-replay`` in a new process.

A child process applies a proposal of three ops (two on one record) and ends
with ``os._exit`` at one fault point (in ``rollback`` mode the apply commits
and the operator rollback crashes, also after its undo and before or
after its receipt; the ``sealed`` legs run on an encrypted corpus sealed
at rest and assert it is sealed again) (:mod:`mind_mem._fault_points`). Then a
door writes a record outside the apply, and ``mm wal-replay`` runs in another
new process. A crash after the proposal says ``applied`` is sealed with every
apply write kept; every other crash is undone: no apply nonce is left, the
door's write is kept, the sentinel record is byte-identical, and no journal
stays pending. Every point is run, none is sampled. A second test crashes a
rollback between its two files and has a door write the record still to be
restored: the step that completes the rollback keeps that record and names it
in its reply and in the receipt. The Postgres legs read
``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from write_class.harness import PASSPHRASE, RECORDS, _snapshot, door, lineage, make_workspace

from mind_mem import undo_journal
from mind_mem.apply_engine import compute_fingerprint
from mind_mem.storage import get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
HERE = os.path.dirname(os.path.abspath(__file__))
CHILD = os.path.join(HERE, "write_class", "crash_child.py")
MD_POINTS = ("after_journal", "after_stamp", "after_replace", "between_ops", "post_checks", "after_status")
PG_POINTS = ("after_row_write", "between_ops", "post_checks", "after_status")
CASES = [("markdown", p, "apply") for p in MD_POINTS] + [("postgres", p, "apply") for p in PG_POINTS]
CASES += [("markdown", "undo_file", "undo"), ("postgres", "undo_file", "undo"), ("sealed", "undo_file", "undo")]
CASES += [("markdown", "undo_file", "rollback"), ("postgres", "undo_file", "rollback")]  # a crash inside an operator rollback
CASES += [("sealed", "undo_file", "rollback")]  # the crashed rollback's replay seals the corpus again
CASES += [(b, p, "rollback") for b in ("markdown", "postgres") for p in ("rollback_undone", "rollback_receipt")]
R1, R2, OUTSIDE = RECORDS[0], RECORDS[1], RECORDS[3]
NONCES = {R1: ["c1", "c3"], R2: ["c2"]}
CORPUS, TASKS, TASK = "decisions/DECISIONS.md", "tasks/TASKS.md", "T-20261205-001"


def _stage(ws: str, ops: tuple[tuple[str, str, str], ...] = ((CORPUS, R1, "c1"), (CORPUS, R2, "c2"), (CORPUS, R1, "c3"))) -> str:
    """Stage one proposal of ``append_list_item`` ops, each ``(file, target, nonce)``; returns its id."""
    pid = "P-20261205-777"
    full = [{"op": "append_list_item", "file": f, "target": t, "list": "Lineage", "item": i} for f, t, i in ops]
    fingerprint = compute_fingerprint({"Type": "edit", "TargetBlock": R1, "Ops": full})
    lines = [f"[{pid}]", f"ProposalId: {pid}", "Type: edit", f"TargetBlock: {R1}", "Risk: low", "Status: staged", "Evidence:"]
    lines += ["- crash points", "Rollback: undo journal", "ProposedBy: test-proposer", f"Fingerprint: {fingerprint}", "Ops:"]
    for where, target, item in ops:
        lines += ["- op: append_list_item", f"  file: {where}", f"  target: {target}", "  list: Lineage", f"  item: {item}"]
    lines += ["FilesTouched:", *sorted({f"- {where}" for where, _t, _i in ops}), "Sources:", "- crash points", "", "---", ""]
    with open(os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md"), "a", encoding="utf-8") as handle:
        handle.write("\n" + "\n".join(lines))
    return pid


def _env() -> dict[str, str]:
    src = os.path.join(os.path.dirname(HERE), "src")
    return {**os.environ, "PYTHONPATH": os.pathsep.join([src, HERE]), "MIND_MEM_SCOPE": "admin"}


def _mm(verb: str, ws: str, *more: str) -> subprocess.CompletedProcess:
    code = f"import sys; from mind_mem import mm_cli; sys.exit(mm_cli.main([{verb!r}, *sys.argv[1:]]))"
    return subprocess.run(
        [sys.executable, "-c", code, ws, *more], env=_env(), capture_output=True, text=True, encoding="utf-8", timeout=120
    )


def _proposal_status(ws: str, pid: str) -> str:
    from mind_mem.apply_engine import find_proposal

    return str((find_proposal(ws, pid)[0] or {}).get("Status", "")).strip()


def _replay(ws: str) -> subprocess.CompletedProcess:
    return _mm("wal-replay", ws)


def _workspace(root: str, backend: str, monkeypatch) -> tuple[str, str | None]:
    """A fresh workspace; ``sealed`` is the encrypted store with the corpus file the apply writes sealed at rest.

    The proposal file stays plaintext, so the apply can write its ``applied`` line and the rollback legs commit first.
    """
    if backend != "sealed":
        return make_workspace(root, backend, 7, _DSN)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws, schema = make_workspace(root, "encrypted", 7, _DSN)
    em, corpus = get_block_store(ws)._em, os.path.join(ws, "decisions", "DECISIONS.md")
    em.encrypt_file(corpus)
    assert em.is_encrypted(corpus), "nothing was sealed"
    return ws, schema


@pytest.mark.parametrize("backend,point,mode", CASES)
def test_a_crash_at_each_point_is_settled_by_the_replay(backend, point, mode, tmp_path, monkeypatch) -> None:
    if backend == "postgres" and not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws, schema = _workspace(str(tmp_path), backend, monkeypatch)
    try:
        pid = _stage(ws)
        sentinel, files = _snapshot(ws)
        child = subprocess.run(
            [sys.executable, CHILD, ws, point, pid, mode], env=_env(), capture_output=True, text=True, encoding="utf-8", timeout=120
        )
        assert child.returncode == 17, f"the child never reached {point}: rc={child.returncode} {child.stderr[-2000:]}"
        assert door((ws, "cas", OUTSIDE, "after-crash"))["ack"]
        if mode == "rollback":  # the crashed rollback's journal is pending, and record-integrity says so
            from mind_mem.record_integrity import _pending_writes

            assert [row["kind"] for row in _pending_writes(ws)] == ["undo_journal"], "a half-done rollback is not named"
            assert _mm("record-integrity", ws).returncode == 1, "a half-done rollback was reported clean"
        replay = _replay(ws)
        assert replay.returncode == 0, replay.stdout + replay.stderr[-2000:]
        store = get_block_store(ws)
        final = {bid: lineage(store.get_by_id(bid)) for bid in RECORDS}
        committed = point == "after_status"
        if mode == "rollback":
            import glob

            from mind_mem.record_integrity import _pending_writes

            assert _pending_writes(ws) == [], "the completed rollback is still named as pending"
            (snap_dir,) = [os.path.dirname(p) for p in glob.glob(os.path.join(ws, "intelligence", "applied", "*", "APPLIED_STATE.json"))]
            assert undo_journal.load_sealed(snap_dir)[0].status == "rolled_back", "the replay did not complete the rollback"
            with open(os.path.join(snap_dir, "APPLY_RECEIPT.md"), encoding="utf-8") as handle:
                receipt = handle.read()
            assert "Result: rolled_back" in receipt and receipt.count("RolledBack:") == 1, "the receipt does not say rolled_back once"
            assert "The reason given: crash points" in receipt, "the reason of the operator is lost"
            assert _proposal_status(ws, pid) == "rolled_back", "the replay did not set the proposal to rolled_back"
        if backend == "sealed":  # the window's crash left the corpus in plaintext with a marker; the replay sealed it again
            from mind_mem.rollback_window import _encryption_of

            assert _encryption_of(ws).is_encrypted(os.path.join(ws, "decisions", "DECISIONS.md")), "the corpus stayed plaintext"
            marks = os.path.join(ws, ".mind-mem-wal", "unsealed")
            assert not (os.listdir(marks) if os.path.isdir(marks) else []), "an unseal marker is left"
        for bid, nonces in NONCES.items():
            for nonce in nonces:
                assert (nonce in final[bid]) is committed, f"{point}: nonce {nonce} of {bid} in {final[bid]}"
        assert "after-crash" in final[OUTSIDE], final[OUTSIDE]
        assert _snapshot(ws) == (sentinel, files), "a record or file outside the apply changed"
        assert undo_journal.pending(ws) == [], "a journal is still pending after the replay"
        getattr(store, "close", lambda: None)()
    finally:
        if schema:
            import psycopg

            with psycopg.connect(_DSN, autocommit=True) as conn:
                conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


@pytest.mark.parametrize("backend,settle", [(b, s) for b in ("markdown", "postgres") for s in ("wal-replay", "apply-undo")])
def test_a_crashed_rollback_keeps_and_names_a_record_a_door_wrote_before_it_completed(backend, settle, tmp_path, monkeypatch) -> None:
    """The rollback crashes after its first file; a door writes the task record; the completing step keeps and names it.

    On Markdown the crash comes before the task file is restored, so the door
    writes a record whose restore is still pending. On Postgres every row is
    restored in one step before the crash point, so the door writes after
    the restore; the completing step keeps and names that record too.
    """
    import glob

    from mind_mem.block_create import create_block
    from mind_mem.governance_gate import get_gate
    from mind_mem.rollback_finish import AFTER_CRASH

    if backend == "postgres" and not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws, schema = _workspace(str(tmp_path), backend, monkeypatch)
    try:
        with get_gate(ws).admit_proposal(proposal_id="SEED-T", content="[]", actor="seed"):
            create_block(
                get_block_store(ws), {"_id": TASK, "Title": "a task", "Status": "open", "Date": "2026-12-05", "Lineage": ["seed-t"]}
            )
        pid = _stage(ws, ((CORPUS, R1, "k1"), (TASKS, TASK, "k2")))
        child = subprocess.run(
            [sys.executable, CHILD, ws, "undo_file", pid, "rollback"],
            env=_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert child.returncode == 17, f"the child never reached undo_file: rc={child.returncode} {child.stderr[-2000:]}"
        assert "k1" not in lineage(get_block_store(ws).get_by_id(R1)), "positive control: the first file was not restored"
        pending = "k2" in lineage(get_block_store(ws).get_by_id(TASK))
        assert pending is (backend == "markdown"), f"{backend}: the task record's restore pending is {pending}"
        assert door((ws, "cas", TASK, "after-crash"))["ack"]
        (snap_dir,) = [os.path.dirname(p) for p in glob.glob(os.path.join(ws, "intelligence", "applied", "*", "APPLIED_STATE.json"))]
        done = _mm(settle, ws) if settle == "wal-replay" else _mm(settle, ws, os.path.basename(snap_dir))
        named = f"; kept, because another writer wrote them: {TASK}"
        assert done.returncode == 0 and f"completed{named}" in done.stdout, done.stdout + done.stderr[-2000:]
        with open(os.path.join(snap_dir, "APPLY_RECEIPT.md"), encoding="utf-8") as handle:
            receipt = handle.read()
        assert f"Reason: {AFTER_CRASH}{named}" in receipt, receipt[-1500:]
        assert "Result: rolled_back" in receipt and receipt.count("RolledBack:") == 1, receipt[-1500:]
        assert _proposal_status(ws, pid) == "rolled_back" and undo_journal.pending(ws) == []
        kept = lineage(get_block_store(ws).get_by_id(TASK))
        assert "after-crash" in kept and ("k2" in kept) is pending, f"the completing step wrote over the door's record: {kept}"
        assert "k1" not in lineage(get_block_store(ws).get_by_id(R1))
    finally:
        if schema:
            import psycopg

            with psycopg.connect(_DSN, autocommit=True) as conn:
                conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")

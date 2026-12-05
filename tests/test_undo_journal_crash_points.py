# Copyright 2026 STARGA, Inc.
"""Every named crash point of the apply and its undo, on both stores, settled by ``mm wal-replay`` in a new process.

A child process applies a proposal of three ops (two on one record) and ends
with ``os._exit`` at one fault point (:mod:`mind_mem._fault_points`). Then a
door writes a record outside the apply, and ``mm wal-replay`` runs in another
new process. A crash after the proposal says ``applied`` is sealed with every
apply write kept; every other crash is undone: no apply nonce is left, the
door's write is kept, the sentinel record is byte-identical, and no journal
stays pending. Every point is run, none is sampled. The Postgres legs read
``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from write_class.harness import RECORDS, _snapshot, door, lineage, make_workspace

from mind_mem import undo_journal
from mind_mem.apply_engine import compute_fingerprint
from mind_mem.storage import get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
HERE = os.path.dirname(os.path.abspath(__file__))
CHILD = os.path.join(HERE, "write_class", "crash_child.py")
MD_POINTS = ("after_journal", "after_stamp", "after_replace", "between_ops", "post_checks", "after_status")
PG_POINTS = ("after_row_write", "between_ops", "post_checks", "after_status")
CASES = [("markdown", p, "apply") for p in MD_POINTS] + [("postgres", p, "apply") for p in PG_POINTS]
CASES += [("markdown", "undo_file", "undo"), ("postgres", "undo_file", "undo")]
R1, R2, OUTSIDE = RECORDS[0], RECORDS[1], RECORDS[3]
NONCES = {R1: ["c1", "c3"], R2: ["c2"]}


def _stage(ws: str) -> str:
    ops = [(R1, "c1"), (R2, "c2"), (R1, "c3")]
    pid = "P-20261205-777"
    full = [{"op": "append_list_item", "file": "decisions/DECISIONS.md", "target": t, "list": "Lineage", "item": i} for t, i in ops]
    fingerprint = compute_fingerprint({"Type": "edit", "TargetBlock": R1, "Ops": full})
    lines = [f"[{pid}]", f"ProposalId: {pid}", "Type: edit", f"TargetBlock: {R1}", "Risk: low", "Status: staged", "Evidence:"]
    lines += ["- crash points", "Rollback: undo journal", f"Fingerprint: {fingerprint}", "Ops:"]
    for target, item in ops:
        lines += ["- op: append_list_item", "  file: decisions/DECISIONS.md", f"  target: {target}", "  list: Lineage", f"  item: {item}"]
    lines += ["FilesTouched:", "- decisions/DECISIONS.md", "Sources:", "- crash points", "", "---", ""]
    with open(os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md"), "a", encoding="utf-8") as handle:
        handle.write("\n" + "\n".join(lines))
    return pid


def _env() -> dict[str, str]:
    src = os.path.join(os.path.dirname(HERE), "src")
    return {**os.environ, "PYTHONPATH": os.pathsep.join([src, HERE]), "MIND_MEM_SCOPE": "admin"}


def _replay(ws: str) -> subprocess.CompletedProcess:
    code = "import sys; from mind_mem import mm_cli; sys.exit(mm_cli.main(['wal-replay', sys.argv[1]]))"
    return subprocess.run([sys.executable, "-c", code, ws], env=_env(), capture_output=True, text=True, encoding="utf-8", timeout=120)


@pytest.mark.parametrize("backend,point,mode", CASES)
def test_a_crash_at_each_point_is_settled_by_the_replay(backend, point, mode, tmp_path, monkeypatch) -> None:
    if backend == "postgres" and not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    ws, schema = make_workspace(str(tmp_path), backend, 7, _DSN)
    try:
        pid = _stage(ws)
        sentinel, files = _snapshot(ws)
        child = subprocess.run(
            [sys.executable, CHILD, ws, point, pid, mode], env=_env(), capture_output=True, text=True, encoding="utf-8", timeout=120
        )
        assert child.returncode == 17, f"the child never reached {point}: rc={child.returncode} {child.stderr[-2000:]}"
        assert door((ws, "cas", OUTSIDE, "after-crash"))["ack"]
        replay = _replay(ws)
        assert replay.returncode == 0, replay.stdout + replay.stderr[-2000:]
        store = get_block_store(ws)
        final = {bid: lineage(store.get_by_id(bid)) for bid in RECORDS}
        committed = point == "after_status"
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

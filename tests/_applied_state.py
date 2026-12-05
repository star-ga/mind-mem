# Copyright 2026 STARGA, Inc.
"""Give a hand-made snapshot what a 5.0.4 apply leaves, so a rollback test can roll it back.

An operator rollback refuses a snapshot with no sealed undo journal
(``APPLIED_STATE.json`` version 2: it does not say what its apply wrote) and
an apply that changed nothing. A test that builds a snapshot and a receipt by
hand calls :func:`applied_snapshot` to stand in for the apply: one journaled
record write after the snapshot, then the seal a committed apply writes.
"""

from __future__ import annotations

import os

from mind_mem.apply_undo import commit_apply
from mind_mem.governance_gate import get_gate
from mind_mem.rollback_rows import _APPLY
from mind_mem.storage import get_block_store
from mind_mem.undo_journal import begin_op, end_op, open_journal

HAND_ID = "D-20990101-901"


def applied_snapshot(snap_dir: str, rel: str = "decisions/DECISIONS.md") -> str:
    """Write one record after the snapshot as an apply op would (journaled), then seal the journal. Returns *snap_dir*."""
    ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.normpath(snap_dir))))
    token = _APPLY.set({"snap_id": os.path.basename(os.path.normpath(snap_dir)), "ws": ws})
    try:
        open_journal(ws, os.path.basename(os.path.normpath(snap_dir)))
        begin_op(0)
        with get_gate(ws).admit_proposal(proposal_id="P-HAND-APPLY", content="[]", actor="test-apply"):
            get_block_store(ws).write_block(
                {"_id": HAND_ID, "Statement": "the hand-made apply's record", "Status": "active", "Date": "2099-01-01"}
            )
        end_op()
        commit_apply(snap_dir)
    finally:
        _APPLY.reset(token)
    return snap_dir

# Copyright 2026 STARGA, Inc.
"""Give a hand-made snapshot what a 5.0.4 apply leaves, so a rollback test can roll it back.

An operator rollback refuses a snapshot with no ``APPLIED_STATE.json`` (it
does not say what its apply wrote) and an apply that changed nothing. A test
that builds a snapshot and a receipt by hand calls :func:`applied_snapshot`
to stand in for the apply: one write to *rel* after the snapshot, then the
state record a real apply writes.
"""

from __future__ import annotations

import os

from mind_mem.apply_state import record_applied_state


def applied_snapshot(snap_dir: str, rel: str = "decisions/DECISIONS.md") -> str:
    """Change *rel* after the snapshot (the apply's write) and record the apply's state. Returns *snap_dir*."""
    ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.normpath(snap_dir))))
    with open(os.path.join(ws, rel), "a", encoding="utf-8") as handle:
        handle.write("\n")
    record_applied_state(ws, snap_dir, [])
    return snap_dir

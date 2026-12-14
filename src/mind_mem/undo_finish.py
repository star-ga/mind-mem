# Copyright 2026 STARGA, Inc.
"""The close of an undone pending journal: every record it names is written first, the journal is closed last.

A retry (``mm apply-undo``) and a replay (``mm wal-replay``, the next apply)
call :func:`finish_undone` after the undo ran. It returns ``(ok, message)``:

* a crashed operator rollback: :func:`mind_mem.rollback_finish.finish` writes
  the receipt and the proposal status, then closes the journal. ``False`` when
  either did not land; the journal then stays pending.
* a failed apply's pending undo: the proposal is set to ``rolled_back``, then
  the receipt, then the journal closes. A proposal status that does not
  persist leaves the journal ``undo_pending`` (not sealed) and the proposal
  ``deferred``; the next retry runs the undo again (a record already put back
  is ``done``, nothing is written) and completes it.
* a crashed apply's journal (``running``) only closes.

Before this close returned its result, the reply said done, ``mm
apply-undo`` exited 0 and the journal was sealed while the proposal still said
``deferred`` (or the rollback's receipt and proposal were not written).
"""

from __future__ import annotations

import os
import sys
from typing import Any

from .undo_journal import UNDO_PENDING, UNDONE, Journal


def _rollback(ws: str, path: str, journal: Journal, snap_dir: str, named: str) -> tuple[bool, str]:
    from . import undo_journal
    from .rollback_finish import AFTER_CRASH, finish

    if journal.status != UNDONE:
        undo_journal.set_status(path, UNDONE)  # the undo ran; finish writes receipt and proposal, then closes it
    if not finish(ws, snap_dir, AFTER_CRASH + named):
        if not os.path.isfile(path):  # closed after its proposal status: only the receipt is gone
            return False, f"the rollback of {journal.snap_id} completed{named}, but its receipt is missing: no rollback record was appended"
        retry = f"`mm apply-undo {ws} {journal.snap_id}` or `mm wal-replay {ws}`"
        why = "its receipt or proposal is not written yet, so its journal stays pending"
        return False, f"the undo of the rollback of {journal.snap_id} ran{named}; {why}: run {retry} again"
    return True, f"rollback of {journal.snap_id} completed{named}"


def _proposal_rolled_back(ws: str, header: dict[str, Any], why: str) -> bool:
    """Set the journal's proposal to ``rolled_back`` once, with its belief update; ``False`` when the status did not persist."""
    from . import proposal_status
    from .apply_engine import _record_belief_update, find_proposal

    source, pid = str(header.get("source_file") or ""), str(header.get("proposal_id") or "")
    if not source or not pid:
        print(f"WARNING: the undo journal of {header.get('snap_id')} names no proposal; no status rolled_back was written", file=sys.stderr)
        return True
    proposal, _source = find_proposal(ws, pid)
    if proposal is not None and str(proposal.get("Status", "")).strip() == "rolled_back":
        return True  # a retry after a receipt write that raised: the status is written once
    if not proposal_status._mark_proposal_status(source, pid, "rolled_back", reason=why):
        return False
    if proposal is not None:  # as every door that sets rolled_back (the post-check door left it to this retry)
        _record_belief_update(ws, str(proposal.get("TargetBlock", "")), 0.0, "rollback")
    return True


def finish_undone(ws: str, path: str, journal: Journal, result: Any) -> tuple[bool, str]:
    """Close one undone pending journal: ``(True, message)``, or ``(False, why it stays pending)`` with nothing sealed."""
    from .apply_engine import update_receipt
    from .apply_undo import _close, _named, _snap_dir

    snap_dir = _snap_dir(ws, journal.snap_id)
    kept = sorted(result.kept) if result is not None else []
    named = f"; kept, because another writer wrote them: {_named(kept)}" if kept else ""
    if journal.header.get("door") == "rollback":
        return _rollback(ws, path, journal, snap_dir, named)
    if journal.status == UNDO_PENDING and result is not None:
        why = "failed apply undone by retry"
        if not _proposal_rolled_back(ws, journal.header, why):
            retry = f"`mm apply-undo {ws} {journal.snap_id}`"
            return False, (
                f"the undo of {journal.snap_id} ran{named}, but its proposal status rolled_back did not persist;"
                f" the undo stays pending and its journal open: run {retry} again"
            )
        receipt = os.path.join(snap_dir, "APPLY_RECEIPT.md")
        if os.path.isfile(receipt):
            update_receipt(receipt, [f"UNDO COMPLETED ({why}): {len(result.ids)} record(s){named}"], {}, "rolled_back")
    _close(path, snap_dir, UNDONE)  # last: every record the journal names is written
    return True, f"undo of {journal.snap_id} done{named}"

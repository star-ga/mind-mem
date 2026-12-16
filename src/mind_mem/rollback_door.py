# Copyright 2026 STARGA, Inc.
"""The operator rollback door: refusal checks, the all-or-nothing undo, the post-checks, then the close.

:func:`rollback_outcome` returns ``(ok, restored)``. *restored* is ``True`` as
soon as the undo of the apply's records ran, also when a later step (the
receipt, the proposal status) was not written and *ok* is ``False``. The MCP
door uses it: the records on disk are then the restored ones, so it flushes
the recall cache and reports the partial state instead of a plain failure.
``apply_engine.rollback`` returns *ok* only.
"""

from __future__ import annotations

import os
import re
import sys

from .rollback_finish import finish as finish_rollback
from .rollback_undo import rollback_applied


def _snapshot(ws: str, receipt_ts: str) -> str | None:
    """The snapshot folder of *receipt_ts*, or ``None`` (the reason is printed)."""
    from . import apply_engine as ae

    # \Z, not $: `$` also matches just before a trailing newline. The class admits no
    # separator, and the gate is the stated reason the snapshot path is safe.
    if not re.match(r"^\d{8}-\d{6}(?:-\d{1,2})?\Z", receipt_ts):
        print(f"ERROR: Invalid receipt timestamp format: {receipt_ts} (expected YYYYMMDD-HHMMSS)")
        return None
    try:
        snap_dir = ae._safe_resolve(ws, os.path.join("intelligence/applied", receipt_ts))
    except ValueError as e:
        print(f"ERROR: {e}")
        return None
    if not os.path.isdir(snap_dir):  # nosec — snap_dir is the resolved path from _safe_resolve; traversal already rejected
        print(f"ERROR: Snapshot directory not found: {snap_dir}")
        return None
    return str(snap_dir)


def _post_checks(ws: str, receipt_ts: str) -> bool:
    """Run the precondition checks on the restored workspace; a failure is announced on stdout and stderr."""
    from . import apply_engine as ae

    print("\n--- Post-rollback checks ---")
    postcheck_ok, report = ae.check_preconditions(ws)
    for r in report:
        print(f"  {r}")
    if not postcheck_ok:
        # Discarding this verdict meant a rollback whose restored corpus fails validation
        # reported exactly like a clean one. stdout is the MCP `log`; stderr is the operator's.
        warning = (
            "WARNING: post-rollback validation FAILED — the workspace was restored, "
            "but the restored corpus does not pass the precondition checks above."
        )
        print(warning)
        print(warning, file=sys.stderr)
        ae._log.warning("rollback_postcheck_failed", receipt_ts=receipt_ts)
    return bool(postcheck_ok)


def rollback_outcome(ws: str, receipt_ts: str, reason: str = "", strict: bool = False) -> tuple[bool, bool]:
    """``apply_engine.rollback`` as ``(ok, restored)``, under both apply locks: *restored* says the records were put back."""
    from .apply_state import holding_apply_locks
    from .proposal_status import line_ends_as_lf

    reason = line_ends_as_lf(reason)  # a CR in a rollback's reason is a line end, not a refusal of the proposal's status write
    outcome: list[tuple[bool, bool]] = []

    @holding_apply_locks
    def locked(held_ws: str) -> bool:
        outcome.append(_rollback_locked(held_ws, receipt_ts, reason, strict))
        return outcome[-1][0]

    locked(ws)
    return outcome[0] if outcome else (False, False)  # no outcome: an apply holds a lock, nothing ran


def _rollback_locked(ws: str, receipt_ts: str, reason: str, strict: bool) -> tuple[bool, bool]:
    from . import apply_engine as ae

    ws = os.path.realpath(ws)
    snap_dir = _snapshot(ws, receipt_ts)
    if snap_dir is None:
        return False, False
    # Only a snapshot whose receipt proves an applied, not yet rolled-back proposal is a
    # rollback target; each refusal check closes a path that used to rewind later writes.
    refusal, _pre_receipt = ae._rollback_refusal(ws, snap_dir, receipt_ts)
    if refusal is None:  # all or nothing, record by record from the apply's journal, under the undo window's locks
        rolled_back_proposal = ae._proposal_id_from_receipt(_pre_receipt) or ""
        print(f"Restoring from snapshot: {snap_dir}")
        metadata = {"door": "apply_engine.rollback", "receipt_ts": receipt_ts, "proposal_id": rolled_back_proposal, "strict": bool(strict)}
        refusal = rollback_applied(ws, snap_dir, metadata)
    if refusal is not None:
        msg = f"ERROR: refusing rollback of {receipt_ts}: {refusal}"
        print(msg)
        print(msg, file=sys.stderr)
        ae._log.warning("rollback_refused", receipt_ts=receipt_ts, reason=refusal)
        return False, False
    postcheck_ok = _post_checks(ws, receipt_ts)
    # Receipt, proposal status, then the journal: until the journal closes, a crash is named and the replay completes it.
    finished, _why = finish_rollback(ws, snap_dir, reason)  # the why is on stderr and in the banner
    if not finished:
        return False, True
    if not postcheck_ok:
        print(f"\n═══ ROLLED BACK from {receipt_ts} — POST-ROLLBACK VALIDATION FAILED ═══")
        return not strict, True
    print(f"\n═══ ROLLED BACK from {receipt_ts} ═══")
    return True, True

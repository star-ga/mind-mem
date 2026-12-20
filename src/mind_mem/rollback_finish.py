# Copyright 2026 STARGA, Inc.
"""The close of an operator rollback: the receipt first, then the proposal status, then the journal.

Up to 5.0.3 the rollback closed its journal (the sealed state said
``rolled_back`` and the journal moved into the snapshot) as soon as its undo
ran, and only then wrote the receipt and the proposal status. A crash between
the two left the records rolled back while the receipt and the proposal said
``applied``, and nothing named it: ``wal-status`` was empty,
``mm record-integrity`` gave 0 and a second rollback was refused.

Now the undo leaves its journal in ``.mind-mem-wal/`` with status ``undone``.
:func:`finish` appends the ``RolledBack`` lines to the receipt (once), sets the
proposal to ``rolled_back`` (once) and only then closes the journal. Until it
closes, ``wal-status`` and ``mm record-integrity`` name the journal, and the
next replay (``mm wal-replay``, the next apply) or ``mm apply-undo <snapshot>``
completes it with this same step. A step that cannot write (a receipt lock
that is not free, a proposal status that does not persist) leaves the journal
pending, so the next replay tries again.
"""

from __future__ import annotations

import os
import sys

from ._fault_points import fire
from .mind_filelock import FileLock, LockTimeout
from .observability import get_logger

_log = get_logger("rollback_finish")
#: The reason a replay or ``mm apply-undo`` writes when it completes a rollback that crashed.
AFTER_CRASH = "operator rollback completed after a crash"


def pending_rollbacks(ws: str, snap_id: str) -> list[str]:
    """The rollback journals of *snap_id* still in the WAL folder (their undo ran or crashed, their close did not)."""
    from . import undo_journal

    out = []
    for path in undo_journal.pending(ws):
        journal = undo_journal.load(path)
        if journal is not None and journal.snap_id == snap_id and journal.header.get("door") == "rollback":
            out.append(path)
    return out


def screened_reason(ws: str, reason: str) -> tuple[str, str | None]:
    """*reason* as the workspace's ``v4.redaction`` policy lets it reach the receipt and the proposal file.

    Returns ``(text, refusal)``; the caller runs it before the restore, so a refusal changes nothing.
    ``redact`` gives the redacted text, ``reject`` with a finding and a malformed policy give a refusal,
    and ``off`` (the default) gives the reason as written. Each pass that ran gets its audit entry.
    """
    from .compliance.audit import record_redaction
    from .compliance.redaction import MODE_OFF, RedactionConfigError, RedactionRefused, redact, redaction_chain_for_workspace, resolve_mode

    if not reason:
        return reason, None
    try:
        mode = resolve_mode(ws)
        if mode == MODE_OFF:
            return reason, None
        result = redact(reason, mode=mode, detectors=redaction_chain_for_workspace(ws))
    except RedactionRefused as exc:  # the message names the detectors and the count, never the value
        record_redaction(ws, exc.result, target="rollback.reason")
        return "", f"the rollback reason: {exc}"
    except RedactionConfigError as exc:
        return "", f"the redaction policy is malformed: {exc}"
    record_redaction(ws, result, target="rollback.reason")
    return result.text, None


def _receipt_written(receipt_path: str, reason: str) -> bool:
    """Append the ``RolledBack`` lines to the receipt once; ``False`` when its lock is not free (the journal stays pending)."""
    from . import apply_engine as ae

    with open(receipt_path, encoding="utf-8") as handle:
        if any(line.startswith("RolledBack:") for line in handle):
            return True  # a replay after a crash that came after this step
    try:
        with FileLock(receipt_path, timeout=5.0), open(receipt_path, "a", encoding="utf-8") as handle:
            handle.write(f"\nRolledBack: {ae._utc_stamp()}\n")
            handle.write("Result: rolled_back\n")
            if reason:  # sanitized as _mark_proposal_status does, so a reason cannot add key lines to the receipt
                first, *rest = ae._sanitize_reason_for_markdown(reason.strip()).split("\n")
                handle.write(f"Reason: {first}\n")
                for line in rest:
                    handle.write(f"  {line}\n")
    except LockTimeout as exc:
        print(f"WARNING: Could not acquire lock for rollback receipt {receipt_path}: {exc}", file=sys.stderr)
        return False
    return True


def _proposal_marked(ws: str, receipt_path: str, reason: str) -> bool:
    """Set the receipt's proposal to ``rolled_back`` once (with its belief update); ``False`` when the status did not persist."""
    from . import apply_engine as ae

    proposal_id = ae._proposal_id_from_receipt(receipt_path)
    if not proposal_id:
        return True
    proposal, source_file = ae.find_proposal(ws, proposal_id)
    if proposal is not None and str(proposal.get("Status", "")).strip() == "rolled_back":
        return True  # a replay after a crash that came after this step
    if source_file and not ae._mark_proposal_status(source_file, proposal_id, "rolled_back", reason=reason):
        return False
    if proposal:
        ae._record_belief_update(ws, proposal.get("TargetBlock", ""), 0.0, "rollback")
    return True


def finish(ws: str, snap_dir: str, reason: str) -> bool:
    """After the rollback's undo of *snap_dir*: receipt, proposal status, then the journal. ``False``: the caller fails."""
    from . import apply_engine as ae
    from . import undo_journal

    fire("rollback_undone")
    try:
        receipt_path = ae._safe_resolve(snap_dir, "APPLY_RECEIPT.md")
    except ValueError as exc:
        print(f"ERROR: receipt path escaped snapshot dir: {exc}", file=sys.stderr)
        return False
    paths = pending_rollbacks(ws, os.path.basename(os.path.normpath(snap_dir)))
    if not os.path.isfile(receipt_path):  # the rollback's refusal checks proved it existed; say so, close the journal
        msg = f"WARNING: APPLY_RECEIPT.md in {snap_dir} disappeared during the rollback; no rollback record was appended."
        print(msg)
        print(msg, file=sys.stderr)
        _log.warning("rollback_receipt_vanished", snap_dir=snap_dir)
        for path in paths:
            undo_journal.close_rollback(path, snap_dir, "rolled_back")
        return False
    receipt_ok = _receipt_written(receipt_path, reason)  # a busy receipt lock keeps the journal pending: the replay writes it
    if receipt_ok:
        fire("rollback_receipt")
    if not _proposal_marked(ws, receipt_path, reason):
        print(
            "WARNING: rollback completed on workspace but proposal status update failed "
            "(lock contention or I/O). The file system reflects the rollback; the "
            "Markdown status marker does not. The rollback journal stays pending until a replay sets it.",
            file=sys.stderr,
        )
        return False
    for path in paths if receipt_ok else ():
        undo_journal.close_rollback(path, snap_dir, "rolled_back")  # last: until here the journal names this rollback
    return True

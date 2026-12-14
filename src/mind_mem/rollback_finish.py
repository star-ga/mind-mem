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


def _not_written(what: str) -> None:
    print(f"WARNING: {what}", file=sys.stderr)
    _log.warning("rollback_proposal_status_not_written", reason=what)


def _proposal_marked(ws: str, proposal_id: str, reason: str) -> bool:
    """Set *proposal_id* to ``rolled_back`` once (with its belief update); ``False`` when the status did not persist.

    A proposal that cannot be found has no status to write: that is named on stderr, and the close goes on."""
    from . import apply_engine as ae

    if not proposal_id:
        _not_written("the rollback names no proposal, so no proposal status rolled_back was written")
        return True
    proposal, source_file = ae.find_proposal(ws, proposal_id)
    if proposal is None or not source_file:
        _not_written(f"proposal {proposal_id} was not found, so its status rolled_back was not written")
        return True
    if str(proposal.get("Status", "")).strip() == "rolled_back":
        return True  # a replay after a crash that came after this step
    if not ae._mark_proposal_status(source_file, proposal_id, "rolled_back", reason=reason):
        return False
    ae._record_belief_update(ws, proposal.get("TargetBlock", ""), 0.0, "rollback")
    return True


def _journal_proposal(paths: list[str]) -> str:
    """The proposal id the rollback journals name (their header is the apply's), or ``""``."""
    from . import undo_journal

    for path in paths:
        journal = undo_journal.load(path)
        if journal is not None and journal.header.get("proposal_id"):
            return str(journal.header["proposal_id"])
    return ""


_STATUS_LOST = (
    "WARNING: rollback completed on workspace but proposal status update failed "
    "(lock contention or I/O). The file system reflects the rollback; the "
    "Markdown status marker does not. The rollback journal stays pending until a replay sets it."
)


def _receipt_vanished(ws: str, snap_dir: str, reason: str, paths: list[str]) -> bool:
    """The receipt disappeared during the rollback: the proposal status (named by the journal), then the close; always ``False``."""
    from . import undo_journal

    msg = f"WARNING: APPLY_RECEIPT.md in {snap_dir} disappeared during the rollback; no rollback record was appended."
    print(msg)
    print(msg, file=sys.stderr)
    _log.warning("rollback_receipt_vanished", snap_dir=snap_dir)
    if not _proposal_marked(ws, _journal_proposal(paths), reason):
        print(_STATUS_LOST, file=sys.stderr)  # the journal is not sealed before the status it records
        return False
    for path in paths:
        undo_journal.close_rollback(path, snap_dir, "rolled_back")
    return False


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
    if not os.path.isfile(receipt_path):  # the rollback's refusal checks proved it existed
        return _receipt_vanished(ws, snap_dir, reason, paths)
    receipt_ok = _receipt_written(receipt_path, reason)  # a busy receipt lock keeps the journal pending: the replay writes it
    if receipt_ok:
        fire("rollback_receipt")
    proposal_id = ae._proposal_id_from_receipt(receipt_path) or _journal_proposal(paths)
    proposal_ok = _proposal_marked(ws, proposal_id, reason)  # written even when the receipt was not: each step runs once
    if not proposal_ok:
        print(_STATUS_LOST, file=sys.stderr)
    if not receipt_ok:
        print(
            "WARNING: rollback completed on workspace but its receipt was not written (the receipt lock "
            "was not free). The rollback journal stays pending until a replay (mm wal-replay) writes it.",
            file=sys.stderr,
        )
    if not (receipt_ok and proposal_ok):
        print(f"\n═══ ROLLBACK INCOMPLETE for {os.path.basename(os.path.normpath(snap_dir))}: its journal stays pending ═══")
        return False
    for path in paths:
        undo_journal.close_rollback(path, snap_dir, "rolled_back")  # last: until here the journal names this rollback
    return True

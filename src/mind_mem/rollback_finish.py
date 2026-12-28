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
from .sealed_text import append_text, text_of
from .storage.refusal import StoreRefused

_log = get_logger("rollback_finish")
#: The reason a replay or ``mm apply-undo`` writes when it completes a rollback that crashed.
AFTER_CRASH = "operator rollback completed after a crash"


def pending_rollbacks(ws: str, snap_id: str) -> list[str]:
    """The rollback journals of *snap_id* still in the WAL folder (their undo ran or crashed, their close did not)."""
    from . import undo_journal
    from .journal_check import why_refused

    out = []
    for path in undo_journal.pending(ws):
        journal = undo_journal.load(path)
        if journal is None or journal.snap_id != snap_id or journal.header.get("door") != "rollback":
            continue
        if not why_refused(ws, journal):  # a refused one is not of this rollback: it stays, and wal-status names it
            out.append(path)
    return out


def _receipt_written(receipt_path: str, reason: str) -> bool:
    """Append the ``RolledBack`` lines to the receipt once; ``False`` when its lock is not free (the journal stays pending)."""
    from . import apply_engine as ae

    if any(line.startswith("RolledBack:") for line in text_of(receipt_path).split("\n")):
        return True  # a replay after a crash that came after this step
    lines = [f"\nRolledBack: {ae._utc_stamp()}", "Result: rolled_back"]
    if reason:  # sanitized as _mark_proposal_status does, so a reason cannot add key lines to the receipt
        first, *rest = ae._sanitize_reason_for_markdown(reason.strip()).split("\n")
        lines += [f"Reason: {first}", *(f"  {line}" for line in rest)]
    try:
        with FileLock(receipt_path, timeout=5.0):
            append_text(receipt_path, "\n".join(lines) + "\n")  # a sealed receipt is opened with its key and stays sealed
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
    proposal, source_file = ae.find_proposal(ws, proposal_id, sealed=True)  # a sealed proposal is marked too, not passed over
    if proposal is not None and str(proposal.get("Status", "")).strip() == "rolled_back":
        return True  # a replay after a crash that came after this step
    if source_file and not ae._mark_proposal_status(source_file, proposal_id, "rolled_back", reason=reason):
        return False
    if proposal:
        ae._record_belief_update(ws, proposal.get("TargetBlock", ""), 0.0, "rollback")
    return True


def _journal_reasons(ws: str, snap_dir: str) -> list[str]:
    """The reasons in the rollback journals of *snap_dir*: the pending ones and those that lie in the snapshot."""
    from . import undo_journal

    kept = [os.path.join(snap_dir, name) for name in os.listdir(snap_dir) if name.startswith("ROLLBACK_JOURNAL-")]
    found = [undo_journal.load(path) for path in (*undo_journal.pending(ws), *kept)]
    snap = os.path.basename(os.path.normpath(snap_dir))
    return [text for j in found if j and j.snap_id == snap and (text := str(j.header.get("reason") or "").strip())]


def reason_kept(ws: str, snap_dir: str, reason: str) -> bool:
    """True when the receipt of *snap_dir* or a proposal file holds the first line of *reason*."""
    from .apply_engine import _sanitize_reason_for_markdown

    first = _sanitize_reason_for_markdown(reason.strip()).split("\n", 1)[0]
    proposed = os.path.join(ws, "intelligence", "proposed")
    names = sorted(os.listdir(proposed)) if os.path.isdir(proposed) else []
    if any(first in _sanitize_reason_for_markdown(given).split("\n", 1)[0] for given in _journal_reasons(ws, snap_dir)):
        return True  # a rollback that did not end: the step that completes it writes the reason
    places = [os.path.join(snap_dir, "APPLY_RECEIPT.md"), *(os.path.join(proposed, name) for name in names)]
    for place in places:
        try:
            if first in text_of(place):
                return True
        except (OSError, StoreRefused):  # gone, refused or sealed with no key: it proves nothing
            continue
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


def receipt_applied(ws: str, snap_dir: str) -> None:
    """The receipt of an apply that died after its commit point: without its last line no rollback would take it."""
    from .apply_engine import update_last_apply_ts, update_receipt

    receipt = os.path.join(snap_dir, "APPLY_RECEIPT.md")
    if not os.path.isfile(receipt):
        return
    text = text_of(receipt)
    last = [line for line in text.splitlines() if line.startswith("Result: ")][-1:]
    if last not in (["Result: applied"], ["Result: rolled_back"]):  # also a line that a full disk cut
        if text and not text.endswith("\n"):
            append_text(receipt, "\n")
        update_last_apply_ts(ws)
        update_receipt(receipt, ["COMMIT SETTLED: the apply ended after its commit"], {}, "applied")

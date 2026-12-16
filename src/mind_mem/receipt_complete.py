# Copyright 2026 STARGA, Inc.
"""The receipt of an apply whose journal was settled as committed.

An apply writes its receipt as ``in_progress`` first and ``applied`` last, after its proposal reads ``applied``.
A process that ended in between leaves the journal ``running`` or ``committed`` and the receipt ``in_progress``; the
operator rollback refuses such a receipt. Every door that closes that journal as committed calls
:func:`complete_receipt` first, so the rollback its reply names (``undo it with rollback``) is accepted.
"""

from __future__ import annotations

import os

#: A process that ended after ``commit_apply`` and before the receipt said ``applied`` left the newest snapshots like that.
#: shortcut: the sweep reads the newest 32 snapshots, not all; the next replay (every apply starts with one) finds a gap at once.
_SWEEP = 32
HEALED = "completed from its sealed journal: the rollback accepts it"  # the end of a replay note
NOTE = "post-checks passed before the proposal was recorded as applied; receipt completed from its journal"


def _complete(snap_dir: str) -> tuple[bool, str]:
    """``(written, why)``: *written* when an ``in_progress`` receipt of *snap_dir* now reads ``applied``; *why*: not written."""
    from .apply_engine import _receipt_result, update_receipt

    receipt = os.path.join(snap_dir, "APPLY_RECEIPT.md")
    if os.path.islink(receipt) or not os.path.isfile(receipt):
        return False, ""  # no receipt this workspace wrote: nothing to complete
    try:
        if _receipt_result(receipt) != "in_progress":
            return False, ""
        update_receipt(receipt, [NOTE], {}, "applied")
    except OSError as exc:
        return False, f"its receipt {receipt} could not be completed ({exc.__class__.__name__}: {exc})"
    return True, ""


def complete_receipt(snap_dir: str) -> str:
    """Set an ``in_progress`` receipt of *snap_dir* to ``applied``: ``""`` when it reads ``applied`` (or none) after, else why not.

    The post-checks of the apply ran before its proposal was recorded as applied, so a committed journal proves they passed."""
    return _complete(snap_dir)[1]


def rollback_refusal(ws: str, snap_id: str) -> str:
    """Why the operator rollback of *snap_id* refuses now (``""`` when it would run): a reply names rollback only when this is empty."""
    from .apply_engine import _rollback_refusal

    snap_dir = os.path.join(os.path.realpath(ws), "intelligence", "applied", snap_id)
    return str(_rollback_refusal(ws, snap_dir, snap_id)[0] or "")


def rollback_advice(ws: str, snap_id: str) -> str:
    """What a reply says about undoing a committed apply: ``undo it with rollback`` only when that rollback runs, else why it refuses."""
    refused = rollback_refusal(ws, snap_id)
    return f"rollback refuses it: {refused}" if refused else "undo it with rollback"


def heal_one(ws: str, snap_id: str) -> tuple[bool, str]:
    """``(written, why not)`` for *snap_id*: its ``in_progress`` receipt is completed only if its sealed journal says ``committed``."""
    from .apply_engine import _receipt_result
    from .undo_journal import COMMITTED, load_sealed

    snap_dir = os.path.join(os.path.realpath(ws), "intelligence", "applied", snap_id)
    receipt = os.path.join(snap_dir, "APPLY_RECEIPT.md")
    if os.path.islink(snap_dir) or _receipt_result(receipt) != "in_progress":  # a receipt that is a link is refused by _complete
        return False, ""
    journal, _why = load_sealed(snap_dir)  # None: a snapshot with no seal (a refused apply)
    if journal is None or journal.status != COMMITTED:
        return False, ""  # a refused or undone apply: its receipt is not this door's to complete
    return _complete(snap_dir)


def heal_sealed_receipts(ws: str, notes: list[str]) -> tuple[int, list[str]]:
    """Under the apply locks: complete the ``in_progress`` receipt of each snapshot whose sealed journal says ``committed``.

    The crash between ``commit_apply`` and the receipt update leaves exactly that. Returns ``(healed, why not)``; *notes* gets one line per
    snapshot healed. A snapshot with no sealed ``committed`` journal (a refused apply) is never touched."""
    root = os.path.join(os.path.realpath(ws), "intelligence", "applied")
    healed, failed = 0, []
    for name in sorted(os.listdir(root))[-_SWEEP:] if os.path.isdir(root) else []:
        written, why = heal_one(ws, name)
        if why:
            failed.append(f"{name}: {why}")
        elif written:
            healed += 1
            notes.append(f"receipt of {name} {HEALED}")
    return healed, failed

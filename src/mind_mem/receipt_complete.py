# Copyright 2026 STARGA, Inc.
"""The receipt of an apply whose journal was settled as committed.

An apply writes its receipt as ``in_progress`` first and ``applied`` last, after its proposal reads ``applied``.
A process that ended in between leaves the journal ``running`` or ``committed`` and the receipt ``in_progress``; the
operator rollback refuses such a receipt. Every door that closes that journal as committed calls
:func:`complete_receipt` first, so the rollback its reply names (``undo it with rollback``) is accepted.
"""

from __future__ import annotations

import os


def complete_receipt(snap_dir: str) -> str:
    """Set an ``in_progress`` receipt of *snap_dir* to ``applied``: ``""`` when it reads ``applied`` (or none) after, else why not.

    The post-checks of the apply ran before its proposal was recorded as applied, so a committed journal proves they passed."""
    from .apply_engine import _receipt_result, update_receipt

    receipt = os.path.join(snap_dir, "APPLY_RECEIPT.md")
    if os.path.islink(receipt) or not os.path.isfile(receipt):
        return ""  # no receipt this workspace wrote: nothing to complete
    try:
        if _receipt_result(receipt) != "in_progress":
            return ""
        update_receipt(
            receipt, ["post-checks passed before the proposal was recorded as applied; receipt completed from its journal"], {}, "applied"
        )
    except OSError as exc:
        return f"its receipt {receipt} could not be completed ({exc.__class__.__name__}: {exc})"
    return ""

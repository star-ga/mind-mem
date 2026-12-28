# Copyright 2026 STARGA, Inc.
"""A staged change of a block lands only on the text that it was made from.

The proposal shows a change and names the block that it changes or retires.
Between the staging and the approval that block can change, or something else can
supersede it. Up to 5.0.7 the approval took what stood there: the change was
lost with no word, and two active successors stayed. The op now carries the
digest of its source (:data:`FIELD`), and the approval refuses with the reason
when the source is another one. A proposal of an older release has no digest: it
is approved as before while the decision that it retires is live.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .block_cas import record_digest
from .read_own_write import get_by_id_current

#: The field of an op, a fingerprinted one, that holds the digest of the block that the op changes.
FIELD = "source_digest"
_VERSION = "b1-"
#: The statuses of a live decision: only such a one can be superseded.
LIVE_STATUSES = frozenset({"active", "in_progress", "monitoring", "completed"})
_RETIRED = frozenset({"superseded", "revoked"})


def digest_of(block: Mapping[str, Any]) -> str:
    """The digest of every field of *block*, as :data:`FIELD` holds it."""
    return _VERSION + record_digest(block)


def concerns(op: Mapping[str, Any]) -> bool:
    """True when the state of the target decides about *op*: it carries a digest, or it retires a decision."""
    return bool(op.get(FIELD)) or _retires(op)


def _retires(op: Mapping[str, Any]) -> bool:
    return op.get("op") == "supersede_decision" or (op.get("status") in _RETIRED and str(op.get("target") or "").startswith("D-"))


def moved(op: Mapping[str, Any], block: Mapping[str, Any] | None) -> str | None:
    """Why *op* may not change *block*, its target as stored now, or ``None``.

    An op with a digest needs the text that it was made from. An op that retires a decision needs a live one, also with no digest.
    """
    staged, target = op.get(FIELD), op.get("target")
    if block is None:
        return f"its source {target} is not in the store any more" if staged else None  # with no digest the op itself says so
    if (staged and digest_of(block) == staged) or not concerns(op):
        return None
    status = str(block.get("Status") or "").strip().lower()
    if _retires(op) and status and status not in LIVE_STATUSES:
        by = str(block.get("SupersededBy") or "").strip()
        return f"its source {target} is superseded by {by}" if by else f"its source {target} is not active any more (Status: {status})"
    return f"its source {target} changed after the proposal was staged" if staged else None


def refusal(store: Any, proposal: Mapping[str, Any]) -> str | None:
    """Why the approval of *proposal* would change another text than the one it was made from, or ``None``."""
    for op in proposal.get("Ops") or []:
        if isinstance(op, Mapping) and concerns(op) and (why := moved(op, get_by_id_current(store, str(op.get("target"))))):
            return f"Blocked: {why}; nothing was changed. Reject the proposal and stage the change again"
    return None

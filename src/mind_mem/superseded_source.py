# Copyright 2026 STARGA, Inc.
"""A staged change that supersedes a block lands only on the text that it was made from.

The proposal shows a successor and names the block that it retires. Between
the staging and the approval that block can change, or something else can
supersede it. Up to 5.0.7 the approval retired what stood there: the change was
lost with no word, and two active successors stayed. The op now carries the
digest of its source (:data:`FIELD`), and the approval refuses with the reason
when the source is another one. A proposal of an older release has no digest
and is approved as before.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .block_cas import record_digest
from .read_own_write import get_by_id_current

#: The field of an op, a fingerprinted one, that holds the digest of the block that the op retires.
FIELD = "source_digest"
_VERSION = "b1-"
#: The statuses of a live decision: only such a one can be superseded.
LIVE_STATUSES = frozenset({"active", "in_progress", "monitoring", "completed"})


def digest_of(block: Mapping[str, Any]) -> str:
    """The digest of every field of *block*, as :data:`FIELD` holds it."""
    return _VERSION + record_digest(block)


def moved(op: Mapping[str, Any], block: Mapping[str, Any] | None) -> str | None:
    """Why *op* may not supersede *block*, its target as stored now, or ``None``. An op with no digest passes."""
    staged, target = op.get(FIELD), op.get("target")
    if not staged:
        return None
    if block is None:
        return f"its source {target} is not in the store any more"
    if digest_of(block) == staged:
        return None
    if by := str(block.get("SupersededBy") or "").strip():
        return f"its source {target} is superseded by {by} since the proposal was staged"
    status = str(block.get("Status") or "").strip().lower()
    if status not in LIVE_STATUSES:
        return f"its source {target} is not active any more (Status: {status or 'none'})"
    return f"its source {target} changed after the proposal was staged"


def refusal(store: Any, proposal: Mapping[str, Any]) -> str | None:
    """Why the approval of *proposal* would retire another text than the one it was made from, or ``None``.

    The store is read only for an op with a digest.
    """
    for op in proposal.get("Ops") or []:
        if not isinstance(op, Mapping) or not op.get(FIELD):
            continue
        if why := moved(op, get_by_id_current(store, str(op.get("target")))):
            return f"Blocked: {why}; nothing was changed. Reject the proposal and stage the change again"
    return None

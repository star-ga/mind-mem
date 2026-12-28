# Copyright 2026 STARGA, Inc.
"""The link from a mutation row to its governance signal, also when the run that staged the signal ended before it wrote it.

``mm skill-optimize`` lands the signal in the block store, then writes its id into the row of the mutation in the history
database. The signal names its mutation (``Object``) and holds its fingerprint (``ContentHash``), so a later run finds it.
"""

from __future__ import annotations

from typing import Any

from ._types import Mutation, ValidationResult
from .history import HistoryStore
from .validator import SkillGovernanceError, fingerprint_of, submit_to_governance

__all__ = ["link_staged", "stage"]


def stage(mutation: Mutation, validation: ValidationResult, workspace: str) -> str:
    """:func:`submit_to_governance`, or the id of the signal of this very mutation when one is there already."""
    try:
        return submit_to_governance(mutation, validation, workspace)
    except SkillGovernanceError as exc:
        if not exc.signal_id:
            raise
        return exc.signal_id


def link_staged(history: HistoryStore, workspace: str, skill_id: str) -> dict[str, str]:
    """Store the signal id in each mutation row of *skill_id* that has a signal and does not name it: ``{mutation: signal}``.

    The block store is read only when a row names no signal.
    """
    from ..storage import get_block_store

    unlinked = [row for row in history.get_pending_mutations(skill_id) if not row["governance_signal_id"]]
    if not unlinked:
        return {}
    staged: dict[tuple[Any, Any], str] = {
        (block.get("Object"), block.get("ContentHash")): str(block["_id"])
        for block in get_block_store(workspace).get_all(active_only=False)
        if str(block.get("_id") or "").startswith("SIG-")
    }
    linked: dict[str, str] = {}
    for row in unlinked:
        key = (row["mutation_id"], fingerprint_of(row["skill_id"], row["mutation_id"], row["proposed_content"]))
        if signal_id := staged.get(key):
            history.update_mutation_status(row["mutation_id"], "validated", signal_id)
            linked[row["mutation_id"]] = signal_id
    return linked

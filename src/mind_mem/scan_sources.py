# Copyright 2026 STARGA, Inc.
"""What a scan knows of the decisions that it proposes to revoke: their text as read, and the revocations that wait already."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from .block_parser import parse_blocks
from .superseded_source import FIELD, digest_of


def revocations_waiting(staged_text: str) -> set[str]:
    """The decisions that a staged proposal revokes. One waits for a person at a time, also when its source changed since."""
    waiting = [b for b in parse_blocks(staged_text) if b.get("Status") == "staged" and isinstance(b.get("Ops"), list)]
    ops = [op for b in waiting for op in b["Ops"] if isinstance(op, dict)]
    return {str(op.get("target")) for op in ops if op.get("op") == "set_status" and op.get("status") == "revoked"}


def decision_reader(ws: str, decisions: Iterable[Mapping[str, Any]] | None) -> Callable[[str], Mapping[str, Any] | None]:
    """The block of an id: from the *decisions* that the scan read, else from the store.

    A database holds the decisions itself: a file of them in the folder can be older, so there the store is asked.
    """
    from .storage import _MARKDOWN_BACKENDS, _backend_name

    read = {str(block.get("_id")): block for block in decisions or ()} if _backend_name(ws) in _MARKDOWN_BACKENDS else {}

    def block_of(block_id: str) -> Mapping[str, Any] | None:
        if block_id in read:
            return read[block_id]
        from .read_own_write import get_by_id_current
        from .storage import get_block_store

        return get_by_id_current(get_block_store(ws), block_id)

    return block_of


def digest_field(block: Mapping[str, Any] | None) -> dict[str, str]:
    """The digest of *block* as a field of an op; nothing for a block that is not there."""
    return {} if block is None else {FIELD: digest_of(block)}

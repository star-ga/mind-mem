# Copyright 2026 STARGA, Inc.
"""Create-only landing of the new blocks an apply operation adds.

A staged decision id is picked when the proposal is staged. Another writer
(another session, another workspace folder on the same database) may land a
record under that id before the proposal is applied, and a plain
``write_block`` would then replace it while the apply reported success.
:func:`create_new_blocks` creates each block only if its id is free and
reports a refusal, naming the id, when it is not.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .block_create import BlockExistsError, create_verified
from .observability import get_logger
from .read_own_write import get_by_id_current

_log = get_logger("apply_create")
#: What ``parse_blocks`` raises on text it cannot parse: not text (Attribute/Type) or a broken block (Value/Runtime).
_PARSE_ERRORS = (AttributeError, TypeError, ValueError, RuntimeError)


def create_new_blocks(store: Any, blocks: Sequence[dict[str, Any]], op_name: str) -> str | None:
    """Create *blocks*; return ``None`` on success or a refusal message.

    Every id is probed first, so a taken id refuses the whole operation
    before any block is written. The create itself is still atomic per
    block, so a writer that takes an id between the probe and the create is
    refused too, and what it took is never replaced.
    """
    for block in blocks:
        if get_by_id_current(store, str(block["_id"])) is not None:
            return _refusal(op_name, str(block["_id"]))
    for block in blocks:
        try:
            create_verified(store, block)  # created only if free, then read back
        except BlockExistsError:
            return _refusal(op_name, str(block["_id"]))
    return None


def _refusal(op_name: str, block_id: str) -> str:
    return f"{op_name}: id {block_id} is already taken by another record; nothing was replaced, stage the change again"


def taken_new_ids(store: Any, proposal: dict[str, Any]) -> list[str]:
    """Ids that the new blocks of *proposal* would take and another record already holds.

    Read before the apply takes its snapshot, so a refusal costs no rollback.
    The create itself still decides at the moment of the write.
    """
    from .block_parser import parse_blocks

    taken: list[str] = []
    for index, op in enumerate(proposal.get("Ops", [])):
        if op.get("op") not in ("append_block", "supersede_decision"):
            continue
        try:
            blocks = parse_blocks(op.get("new_block") or op.get("patch") or "")
        except _PARSE_ERRORS as exc:  # the op reports its own parse failure when it runs; the probe names the skip
            _log.warning("taken_new_ids_unparsed", op=str(op.get("op")), index=index, error=type(exc).__name__)
            continue
        taken.extend(str(b["_id"]) for b in blocks if b.get("_id") and get_by_id_current(store, str(b["_id"])) is not None)
    return taken


def verified_records(ws: str, proposal: dict[str, Any]) -> list[dict[str, Any]]:
    """``[{"block_id", "record_digest"}]`` for each new block of an applied *proposal*, each read back from the store."""
    from .block_create import verify_readback
    from .block_parser import parse_blocks
    from .storage import get_block_store

    store = get_block_store(ws)
    out: list[dict[str, Any]] = []
    for op in proposal.get("Ops", []):
        if op.get("op") in ("append_block", "supersede_decision"):
            for i, block in enumerate(parse_blocks(op.get("new_block") or op.get("patch") or "")):
                if op.get("op") == "supersede_decision" and i == 0 and op.get("target"):
                    block = {**block, "Supersedes": str(op["target"])}  # the op points the successor at what it retired
                if block.get("_id"):
                    out.append({"block_id": str(block["_id"]), "record_digest": verify_readback(store, block), "verified": True})
    return out

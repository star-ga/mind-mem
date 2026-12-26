# Copyright 2026 STARGA, Inc.
"""What a proposal that changes a record in place left in the store, asked before the proposal is called rejected.

A new record names itself (:func:`mind_mem.apply_create.live_texts`). An op
that sets a field, a status, a list item or a range leaves no id of its own,
so its value is compared with the record. A value that was there before the
proposal is no reason to refuse: the receipt of an apply that was not undone is.
"""

from __future__ import annotations

import glob
import os
from collections.abc import Mapping
from typing import Any

from .apply_create import _same
from .observability import get_logger
from .path_redact import public_cause
from .read_own_write import get_by_id_current

_log = get_logger("live_changes")


def landed_changes(ws: str, store: Any, proposal: Mapping[str, Any]) -> list[str]:
    """``target (what)`` for each op that changes a record in place and whose value the record has now."""
    out: list[str] = []
    for op in proposal.get("Ops", []):
        target = str(op.get("target") or "")
        what = _change_of(op)
        if not target or what is None:
            continue
        if op.get("op") == "replace_range":
            there = _in_file(ws, str(op.get("file") or ""), target, str(op.get("patch") or ""))
        else:
            there = _in_record(get_by_id_current(store, target), op)
        if there:
            out.append(f"{target} ({what})")
    return list(dict.fromkeys(out))


def _change_of(op: Mapping[str, Any]) -> str | None:
    kind = op.get("op")
    if kind == "update_field":
        return str(op.get("field"))
    return {"set_status": "Status", "append_list_item": str(op.get("list")), "replace_range": "text"}.get(str(kind))


def _in_record(block: Mapping[str, Any] | None, op: Mapping[str, Any]) -> bool:
    if block is None:
        return False
    if op.get("op") == "append_list_item":
        items = block.get(str(op.get("list")))
        item = str(op.get("item", "")).strip().strip('"').strip("'")  # as the op writes it
        return any(_same(entry, item) for entry in (items if isinstance(items, list) else [items]))
    field, value = ("Status", op.get("status")) if op.get("op") == "set_status" else (str(op.get("field")), op.get("value"))
    return field in block and _same(block[field], value)


def _in_file(ws: str, name: str, target: str, patch: str) -> bool:
    """Whether the record *target* in the corpus file *name* holds *patch*. A file that cannot be read counts as holding it."""
    from .apply_writes import record_segments
    from .block_store import _safe_child_path
    from .sealed_text import text_of
    from .storage.refusal import StoreRefused

    if not patch.strip():
        return False
    try:
        path = _safe_child_path(ws, name)
        segment = record_segments(text_of(path)).get(target, "") if os.path.isfile(path) else ""
    except (OSError, ValueError, StoreRefused) as exc:
        _log.warning("live_change_not_read", target=target, reason=public_cause(exc))
        return True
    return " ".join(patch.split()) in " ".join(segment.split())


def applied_and_not_undone(ws: str, proposal_id: str) -> bool:
    """Whether a receipt of an apply of *proposal_id* does not end with ``rolled_back``. One that cannot be read counts.

    Up to 5.0.6 the undo of a killed apply left its receipt open: the sealed state beside it says ``undone``.
    """
    from . import undo_journal
    from .sealed_text import text_of
    from .storage.refusal import StoreRefused

    pattern = os.path.join(glob.escape(os.path.realpath(ws)), "intelligence", "applied", "*", "APPLY_RECEIPT.md")
    for path in glob.glob(pattern):
        try:
            lines = [line.strip() for line in text_of(path).splitlines()]
        except (OSError, ValueError, StoreRefused) as exc:
            _log.warning("receipt_not_read", snapshot=os.path.basename(os.path.dirname(path)), reason=public_cause(exc))
            return True
        results = [line for line in lines if line.startswith("Result: ")]
        if f"Proposal: {proposal_id}" in lines and (not results or results[-1] != "Result: rolled_back"):
            sealed, _why = undo_journal.load_sealed(os.path.dirname(path))
            if sealed is None or sealed.status != undo_journal.UNDONE:
                return True
    return False

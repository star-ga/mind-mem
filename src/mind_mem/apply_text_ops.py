# Copyright 2026 STARGA, Inc.
"""The rules of a block write, for the two ops that write text into a Markdown corpus file.

``insert_after_block`` and ``replace_range`` splice a patch into a file, so
they do not pass ``store.write_block``. Up to 5.0.6 nothing checked what the
patch held: a record header of an id that was taken gave a second record under
that id, the close record said that nothing landed, and the undo put the wrong
one back. :func:`text_op_refusal` compares the file before and after the op,
and :func:`admitted_records` asks the open admission for each record that the
op changes, which also names it as landed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from .block_parser import BLOCK_HEADER_RE, parse_blocks
from .path_redact import public_cause


def op_text(op: Mapping[str, Any]) -> Any:
    """The block text that *op* writes: a supersede takes ``new_block`` first, every other op its ``patch``. As stored: it can be no text.

    Each check reads this one answer, so a harmless ``new_block`` beside the ``patch`` hides nothing from it.
    """
    first, second = ("new_block", "patch") if op.get("op") == "supersede_decision" else ("patch", "new_block")
    return op.get(first) or op.get(second) or ""


def duplicate_ids(text: str) -> set[str]:
    """The ids that head more than one record in *text*."""
    return {bid for bid, count in _ids(text).items() if count > 1}


def _ids(text: str) -> Counter[str]:
    from .record_gaps import boundary_lines

    lines, indices = boundary_lines(text)
    return Counter(match.group(1) for i in indices if (match := BLOCK_HEADER_RE.match(lines[i])))


def text_op_refusal(ws: str | None, store: Any, path: str, before: str, after: str, op_name: str) -> str | None:
    """Why the op may not turn the text *before* of the file *path* into *after*, or ``None``."""
    old, new = _ids(before), _ids(after)
    doubled = sorted(bid for bid, count in new.items() if count > 1 and count > old[bid])
    if doubled:
        return f"{op_name}: {', '.join(doubled)} would be two times in the file; nothing was written, stage the change again"
    created = sorted(new.keys() - old.keys())
    if not created or ws is None or store is None:
        return None
    return _place_refusal(ws, store, path, created, op_name) or _slot_refusal(ws, store, after, created, op_name)


def _place_refusal(ws: str, store: Any, path: str, created: list[str], op_name: str) -> str | None:
    """A new record needs a free id, and its text must be in the file where the store looks for that id."""
    import os

    from .block_store import _resolve_block_file
    from .read_own_write import get_by_id_current

    for bid in created:
        home = _resolve_block_file(ws, bid)
        if home is None or os.path.realpath(home) != os.path.realpath(path):
            return f"{op_name}: a record {bid} does not belong in {os.path.basename(path)}; nothing was written"
        if get_by_id_current(store, bid) is not None:
            return f"{op_name}: id {bid} is already taken by another record; nothing was written, stage the change again"
    return None


def _slot_refusal(ws: str, store: Any, after: str, created: list[str], op_name: str) -> str | None:
    from .closed_slots import ClosedSlotError, _validate_slot_payload
    from .read_own_write import get_all_current

    blocks = [block for block in parse_blocks(after) if block.get("_id") in created]
    try:
        _validate_slot_payload(ws, blocks, active_blocks=get_all_current(store, active_only=True))
    except ClosedSlotError as exc:
        return f"{op_name}: {public_cause(exc)}"
    return None


@contextmanager
def admitted_records(ws: str | None, before: str, after: str) -> Iterator[None]:
    """Around the file write: the open admission must cover each record that the op changes; a failed write lands none.

    With no *ws* (a direct call on a file outside a workspace) there is no gate to ask.
    """
    from .admission import require_admission
    from .apply_writes import digest_of, record_segments
    from .block_provenance import extract_provenance

    if ws is None:
        yield
        return
    old, new = record_segments(before), record_segments(after)
    changed = {bid for bid, text in new.items() if digest_of(bid, text) != digest_of(bid, old.get(bid))}
    blocks = [block for block in parse_blocks(after) if block.get("_id") in changed]
    landed: list[tuple[Any, str]] = []
    try:
        for block in blocks:
            bid = str(block["_id"])
            landed.append((require_admission(bid, status=block.get("Status"), provenance=extract_provenance(block)), bid))
        yield
    except BaseException:
        for receipt, bid in landed:
            receipt.landings.discard(bid)
        raise

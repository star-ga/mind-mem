# Copyright 2026 STARGA, Inc.
"""Which blocks a compaction sweep takes: those with a closed status and a date before the cutoff."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import Any

from .field_text import FieldTypeError, text_of_field
from .observability import get_logger

__all__ = ["SKIPPED", "old_blocks"]

_log = get_logger("compaction")

#: The first words of the action line of a block that a sweep left alone because a field has the wrong type.
SKIPPED = "Skipped "


def old_blocks(blocks: Iterable[dict[str, Any]], statuses: Collection[str], cutoff: str) -> tuple[list[dict[str, Any]], list[str]]:
    """The blocks of *blocks* with a status in *statuses* and a date before *cutoff*, and a line for each unreadable one.

    A block with no date is never taken. One hand-written list in place of a date or a status leaves out that block
    alone, and the sweep goes on.
    """
    chosen, skipped = [], []
    for block in blocks:
        try:
            if text_of_field(block, "Status") in statuses and text_of_field(block, "Date", "9999-99-99") < cutoff:
                chosen.append(block)
        except FieldTypeError as exc:
            _log.warning("compaction_block_skipped", reason=exc.words)
            skipped.append(f"{SKIPPED}{exc.words}")
    return chosen, skipped

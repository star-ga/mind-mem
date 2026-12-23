# Copyright 2026 STARGA, Inc.
"""The text the index binds into its ``status`` column.

Admission is decided on the RAW ``Status`` value when the index is built. The
column is read again later: the graph boost, the admitted and withheld counts,
the chain-head fetch, the fact-parent injection and the Merkle leaf set each
put the cell to :func:`~mind_mem.admissibility.is_admissible_status`. So the
cell must get the same verdict as the raw value it stands for.

A text status is bound unchanged. Any other value (a list, a set, a mapping, a
number) is bound as its admission class: ``""`` (unstated, served) when the raw
value is admissible, and :data:`~mind_mem.admissibility.UNREADABLE_STATUS`
(withheld) when it is not. That is the mapping the live-status map already
uses (``admissibility._parse_statuses``), so a fresh index and a stale one
give one verdict. The text of a list is not used: ``["active"]`` is withheld,
but its text ``active`` is served.

A value that holds the tombstone word (an item of a list, tuple or set, a key
or a value of a dict) is bound as the word itself, so each reader of the cell
withholds it, also when a release names the id: a release never readmits a
tombstone.
"""

from __future__ import annotations

from .admissibility import UNREADABLE_STATUS, is_admissible_status
from .derivation_closure import TOMBSTONE_STATUS, is_tombstoned

__all__ = ["status_cell"]


def status_cell(raw: object) -> str:
    """The ``status`` cell for a raw ``Status``: its text, or its admission class."""
    if isinstance(raw, str):
        return raw
    return TOMBSTONE_STATUS if is_tombstoned(raw) else "" if is_admissible_status(raw) else UNREADABLE_STATUS

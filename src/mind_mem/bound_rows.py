# Copyright 2026 STARGA, Inc.
"""The mark of a search row that its leg already bound to the block its file holds now.

A leg of a search reads the file of each row it serves and binds the row to the
current block: the full-text leg keeps a row only while the file holds the text
it matched, and the vector leg only while the block gives the digest the row
holds. The exit of the search (:func:`mind_mem.search_exits.current_rows`) then
takes such a row with no second read of its file and no second bind of its text,
and binds each row of a leg that did not (a database store, the scan, a leg of an
extension). The read admission stays at the exit for every row.

The mark is the type of the row, made here alone, together with the block it was
bound to. A caller can not set it with a value: a row that comes from a file, a
remote store or a request is a plain mapping, and a copy of a bound row is one
too, so it is bound again.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["block_of", "bound"]


class _Bound(dict):  # type: ignore[type-arg]
    """A row that a leg bound; :attr:`block` is the current block it was bound to."""

    __slots__ = ("block",)
    block: Mapping[str, Any]


def bound(row: Mapping[str, Any], block: Mapping[str, Any]) -> dict[str, Any]:
    """*row* marked as bound by its leg to the current *block*."""
    marked = _Bound(row)
    marked.block = block
    return marked


def block_of(row: object) -> Mapping[str, Any] | None:
    """The current block that a leg bound *row* to, or None when no leg bound it."""
    return row.block if type(row) is _Bound else None

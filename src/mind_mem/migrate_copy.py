# Copyright 2026 STARGA, Inc.
"""Copy blocks into another store without replacing any record it already holds.

``mm migrate-store`` used ``write_block``, an upsert, and reported success
from the row count alone. Against a Postgres schema that another workspace
also writes, it replaced that workspace's record of the same id and still
said ``verified``. :func:`copy_blocks` creates each block only if its id is
free and reads it back. An id the destination already holds with the same
content is left as it is (a re-run of the migration); an id it holds with
other content is skipped and reported as a conflict. Both comparisons take
every content field, lists and maps included (``block_cas.record_fields``).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .block_cas import record_fields
from .block_create import BlockExistsError, WriteVerificationError, create_verified
from .read_own_write import get_by_id_current


@dataclass
class CopyResult:
    written: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)

    def receipt_fields(self) -> dict[str, Any]:
        """The receipt lines of the copy: what landed, what was there already, what was refused."""
        return {"rows_unchanged": len(self.unchanged), "conflicts": len(self.conflicts), "conflict_ids": self.conflicts[:50]}


def copy_blocks(dst: Any, blocks: Iterable[dict[str, Any]]) -> CopyResult:
    """Create each of *blocks* in *dst*; never replace a destination record."""
    result = CopyResult()
    for block in blocks:
        block_id = str(block.get("_id"))
        try:
            create_verified(dst, block)
            if (diff := _first_difference(block, get_by_id_current(dst, block_id))) is not None:
                raise WriteVerificationError(f"read-after-write: {block_id!r} holds a different {diff} than the one written")
            result.written.append(block_id)
        except BlockExistsError:
            same = _first_difference(block, get_by_id_current(dst, block_id)) is None
            (result.unchanged if same else result.conflicts).append(block_id)
        except Exception as exc:  # reported per id in the receipt, as before
            result.errors.append({"id": block_id, "error": str(exc)[:200]})
    return result


def _first_difference(block: dict[str, Any], stored: dict[str, Any] | None) -> str | None:
    """The first content field (lists included) where *stored* differs from *block*; ``None`` when they are equal."""
    if stored is None:
        return "record"
    want, have = record_fields(block), record_fields(stored)
    return next((name for name in sorted(set(want) | set(have)) if want.get(name) != have.get(name)), None)

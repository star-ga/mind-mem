# Copyright 2026 STARGA, Inc.
"""Land a record under a content-addressed id without ever replacing the record that holds it.

An ingest event (``ingest-serve``) and an imported record take an id derived
from their content, so a producer retry or a WAL replay lands the same id a
second time. Up to the 5.0.4 review that second landing was a ``write_block``
upsert: it replaced the stored record, and a field an operator had added
since (a review note, a release) was dropped while the reply said success.

:func:`land_once` creates the record only when its id is free. When a
record already holds the id it is kept as it is and the id is reported as a
duplicate (:func:`collect_duplicates` gathers them for a reply).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from .block_create import BlockExistsError, create_block

_DUPLICATES: ContextVar[list[str] | None] = ContextVar("mind_mem_ingest_duplicates", default=None)


def land_once(store: Any, block: dict[str, Any]) -> str:
    """Create *block* if its id is free; keep the record that holds it otherwise. Returns the id."""
    block_id = str(block["_id"])
    try:
        create_block(store, block)
    except BlockExistsError:
        collected = _DUPLICATES.get()
        if collected is not None:
            collected.append(block_id)
    return block_id


@contextmanager
def collect_duplicates() -> Iterator[list[str]]:
    """Gather the ids that :func:`land_once` found already held, inside the block."""
    found: list[str] = []
    token = _DUPLICATES.set(found)
    try:
        yield found
    finally:
        _DUPLICATES.reset(token)

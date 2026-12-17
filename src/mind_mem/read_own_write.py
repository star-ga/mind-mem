# Copyright 2026 STARGA, Inc.
"""Read a record as the primary holds it, for the check that follows a write.

A store that serves reads from a replica (``ReplicatedPostgresBlockStore``) can
answer a read with a copy older than the write that came just before it. Any
read that feeds a write decision (the read-after-write check of a door, the
digest a read-change-write or a delete expects, the holder of a taken id) must
see the write. A store without a primary of its own has one copy, so its
``get_by_id`` already does.
"""

from __future__ import annotations

from typing import Any, cast


def get_by_id_current(store: Any, block_id: str) -> dict[str, Any] | None:
    """``store.get_by_id(block_id)``, read from the primary when *store* routes reads to a replica.

    The lookup is on the class, so a test double that invents attributes is read as it was before.
    """
    # store is duck-typed, so its reads are Any; the cast states the result type.
    if callable(getattr(type(store), "get_by_id_primary", None)):
        return cast("dict[str, Any] | None", store.get_by_id_primary(block_id))
    return cast("dict[str, Any] | None", store.get_by_id(block_id))


def get_all_current(store: Any, *, active_only: bool = False) -> list[dict[str, Any]]:
    """``store.get_all(...)``, read from the primary when *store* routes reads to a replica.

    A check that decides on the active list (the closed-slot validation of a
    write) must see a record that landed a moment ago.
    """
    if callable(getattr(type(store), "get_all_primary", None)):
        return cast("list[dict[str, Any]]", store.get_all_primary(active_only=active_only))
    return cast("list[dict[str, Any]]", store.get_all(active_only=active_only))

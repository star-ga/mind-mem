# Copyright 2026 STARGA, Inc.
"""Where a block belongs, for a recompaction: its scope and its namespace.

One text made from two blocks can be read wherever the new block lies. So a
recompaction joins only blocks of one place, and the proposal names the scope.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .namespace_retrieval import namespace_for_path

Place = tuple[str, str | None]


def place_of(block: Mapping[str, Any]) -> Place:
    """``(scope, namespace)`` of *block*. A block with no ``Scope`` is ``global``, as a correction of it is."""
    raw = block.get("Scope")
    scope = " ".join(sorted(map(str, raw))) if isinstance(raw, (list, tuple)) else " ".join(str(raw or "").split())
    return scope or "global", namespace_for_path(block.get("_source_file") or "decisions")


def of_one_place(cluster: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The blocks of *cluster* that belong where its first one does, in their order."""
    home = place_of(cluster[0])
    return [block for block in cluster if place_of(block) == home]

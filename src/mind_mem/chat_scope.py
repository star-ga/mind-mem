#!/usr/bin/env python3
"""Scope chat citations to the blocks one answer retrieved.

Opt-in: ``retrieval.structure_first.scope_citations`` must be the literal ``true``.
While ``require_in_evidence`` is on, ``chat_with_memory`` hands ``validate_answer``
a flag reader from ``scope_flag_reader``. ``validate_answer`` calls it at most once,
and only for a cited id outside its own evidence set, so with the key absent the
check builds no second id set and reads no config while every citation was
retrieved, and a report keeps its bytes (a cited block that exists but was not
retrieved stays "outside the recalled evidence", never "unresolvable").

Copyright STARGA, Inc.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any


def scope_citations_enabled(config: Mapping[str, Any] | None) -> bool:
    """True only for ``retrieval.structure_first.scope_citations is True``; any other shape is OFF."""
    retrieval = config.get("retrieval") if isinstance(config, Mapping) else None
    section = retrieval.get("structure_first") if isinstance(retrieval, Mapping) else None
    return isinstance(section, Mapping) and section.get("scope_citations") is True


def scope_flag_reader(workspace: str) -> Callable[[], bool]:
    """Return a zero-argument reader of the flag for *workspace*; nothing is read until it is called."""

    def read() -> bool:
        from ._recall_core import _get_config

        return scope_citations_enabled(_get_config(workspace))

    return read

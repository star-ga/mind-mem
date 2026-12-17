#!/usr/bin/env python3
"""Scope a chat citation resolver to the blocks one answer retrieved.

Opt-in: ``retrieval.structure_first.scope_citations`` must be the literal ``true``.
While ``require_in_evidence`` is on, ``scoped_resolver`` returns a wrapper; with the
key absent that wrapper gives the same answer as the plain resolver, so a report
keeps its bytes (a cited block that exists but was not retrieved stays "outside
the recalled evidence", never "unresolvable"). The flag is read only for a cited
id outside the retrieved set.

Copyright STARGA, Inc.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any


def scope_citations_enabled(config: Mapping[str, Any] | None) -> bool:
    """True only for ``retrieval.structure_first.scope_citations is True``; any other shape is OFF."""
    retrieval = config.get("retrieval") if isinstance(config, Mapping) else None
    section = retrieval.get("structure_first") if isinstance(retrieval, Mapping) else None
    return isinstance(section, Mapping) and section.get("scope_citations") is True


def scoped_resolver(resolver: Callable[[str], bool], scope_ids: Iterable[str], enforce: bool, workspace: str) -> Callable[[str], bool]:
    """Return *resolver*, or a wrapper that rejects an id outside *scope_ids* when the flag is on.

    The flag is read lazily: only for an id outside the retrieved set (the one case where it changes
    the answer), and at most once per wrapper. A report whose citations all sit inside the
    retrieved set therefore costs the OFF path no config read.
    """
    if not enforce:
        return resolver
    state: dict[str, Any] = {}

    def _scoped(block_id: str) -> bool:
        if "scope" not in state:
            state["scope"] = frozenset(str(item) for item in scope_ids)
        scope = state["scope"]
        if not scope:
            return resolver(block_id)
        if isinstance(block_id, str) and block_id.strip() in scope:
            return resolver(block_id)
        if "flag" not in state:
            from ._recall_core import _get_config

            state["flag"] = scope_citations_enabled(_get_config(workspace))
        return False if state["flag"] else resolver(block_id)

    return _scoped

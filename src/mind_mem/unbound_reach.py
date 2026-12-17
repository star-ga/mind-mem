"""What an unbound caller (no principal, e.g. a stdio session) is served from an indexed or store-backed leg.

The scan leg reads the root corpus and the declared custom roots for an
unbound caller; it never walks ``shared/`` or ``agents/<id>/``. The SQLite
index narrows its candidate SQL to the same set (``sqlite_index._caller_view``).
A store-backed leg (PostgreSQL, a declared ``RecallBackend``) answers from one
table that holds every namespace, so its hits are cut to that set here, after
the store answers and before any ranking work.

Copyright STARGA, Inc.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any


def _hit_namespace(hit: Mapping[str, Any]) -> str | None:
    """The one namespace the hit's source claims name; "" for no claim; None for a malformed claim or two that disagree."""
    from .namespace_retrieval import namespace_for_path

    claims = {namespace_for_path(hit[field]) for field in ("_source_file", "file") if hit.get(field) not in (None, "")}
    if not claims:
        return ""
    return claims.pop() if len(claims) == 1 else None


def unbound_hits(hits: list[dict], config_of: Callable[[], Mapping[str, Any]]) -> list[dict]:
    """Keep the hits of the root corpus and of declared custom roots; return *hits* itself when nothing is cut.

    A hit with no source claim names no namespace to cross and is kept, as an
    unbound caller always received it (a store row without a file path, a
    backend that reports no source). A malformed claim, or two claims that
    disagree, is withheld. *config_of* is called at most once, and only for a
    hit outside the three built-in roots.
    """
    from .namespace_retrieval import declared_custom_namespaces

    custom: tuple[str, ...] | None = None
    kept: list[dict] = []
    for hit in hits:
        namespace = _hit_namespace(hit)
        if namespace is None or namespace == "shared" or namespace.startswith("agents/"):
            continue
        if namespace not in ("", "workspace"):
            if custom is None:
                try:
                    custom = declared_custom_namespaces(config_of())
                except ValueError:
                    custom = ()
            if namespace not in custom:
                continue
        kept.append(hit)
    return hits if len(kept) == len(hits) else kept


__all__ = ["unbound_hits"]

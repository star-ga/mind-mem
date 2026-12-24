# Copyright 2026 STARGA, Inc.
"""What ``recall.backend`` with ``recall.vector_enabled`` asks of a recall, at every door, and what the answer says.

``vector_enabled: true`` switches the vector search on; ``vector`` runs it alone. The setting is read here, apart from
the backends, so that the core recall can mark its answers without importing them.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, TypeVar

#: Set in the hybrid search's own BM25 leg: its ``recall()`` runs the scan and says nothing about the setting.
_IN_LEG: ContextVar[bool] = ContextVar("mind_mem_hybrid_leg", default=False)
_F = TypeVar("_F", bound=Callable[..., Any])


#: The words of ``recall.backend``; any other value is read as not set, and the answer names it.
KNOWN = frozenset({"scan", "bm25", "tfidf", "sqlite", "vector", "hybrid"})


def resolve(recall_cfg: object) -> tuple[str, dict[str, Any] | None]:
    """The legs of ``recall.backend`` with ``recall.vector_enabled``, and the marker the answer carries, if any.

    ``vector``: the vector search alone. Any other value: both legs when ``vector_enabled`` is true (that choice
    switches the vector search on), and for ``hybrid`` also when it is not set; else BM25 alone. ``hybrid`` with an
    explicit false is BM25 alone, and the marker says so. An unknown word is read as not set, and the marker names it.
    """
    from .path_redact import config_value

    cfg = recall_cfg if isinstance(recall_cfg, dict) else {}
    value, enabled = cfg.get("backend"), cfg.get("vector_enabled")
    marker: dict[str, Any] | None = None
    if value is not None and (not isinstance(value, str) or value not in KNOWN):  # a hand-edited list is not hashable
        said = f"recall.backend {config_value(value)!r} is not a known backend, so it is read as not set"
        marker, value = {"leg": "setting", "reason": "unknown_backend", "message": said}, None
    if value == "vector":
        return "vector", marker
    if enabled is True or (value == "hybrid" and enabled is None):
        return "hybrid", marker
    if value == "hybrid":
        said = "recall.vector_enabled is false, so the vector leg of the hybrid search is off"
        return "bm25", {"leg": "vector", "reason": "vector_off_by_setting", "message": said}
    return "bm25", marker


def with_setting_marker(found: Any, config: object) -> Any:
    """*found*, marked with the marker of the recall setting in *config* (:func:`resolve`); not inside the BM25 leg."""
    marker = None if _IN_LEG.get() else resolve(config.get("recall") if isinstance(config, dict) else None)[1]
    if marker is None:
        return found
    from .hybrid_recall import RecallResults, _merge_leg_markers

    marked = found if isinstance(found, RecallResults) else RecallResults(list(found))
    marked.degraded = _merge_leg_markers(getattr(marked, "degraded", None), marker)
    return marked


def says_the_setting(get_config: Callable[[str], object]) -> Callable[[_F], _F]:
    """A recall of a workspace whose answer carries the marker of its recall setting (see :func:`resolve`)."""

    def decorate(fn: _F) -> _F:
        @functools.wraps(fn)
        def wrapper(workspace: str, *args: Any, **kwargs: Any) -> Any:
            return with_setting_marker(fn(workspace, *args, **kwargs), get_config(workspace))

        return wrapper  # type: ignore[return-value]

    return decorate

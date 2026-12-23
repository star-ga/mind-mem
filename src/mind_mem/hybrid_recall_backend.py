# Copyright 2026 STARGA, Inc.
"""``recall.backend = "hybrid"`` as a backend of the core recall: the same two legs at every door.

The MCP, REST and gRPC recall run :class:`~mind_mem.hybrid_recall.HybridBackend`
for this setting. The Python ``recall()``, ``mm recall`` and the recall command
read the same setting through ``_recall_core._load_backend``; without this
backend they ran the BM25 scan alone and said nothing. The BM25 leg of the
hybrid search calls ``recall()`` itself, so inside that leg the setting gives
the scan, never the hybrid search again.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ._recall_core import RecallBackend

_IN_LEG: ContextVar[bool] = ContextVar("mind_mem_hybrid_leg", default=False)


class HybridRecallBackend(RecallBackend):
    """The hybrid search behind the core recall's backend interface."""

    execution_backend = "hybrid"

    def __init__(self, recall_cfg: dict[str, Any]) -> None:
        self._config = recall_cfg

    def search(self, workspace: str, query: str, limit: int = 10, active_only: bool = False) -> list[dict]:
        from .hybrid_recall import HybridBackend

        found: list[dict] = HybridBackend(config=self._config).search(query, workspace, limit=limit, active_only=active_only)
        return found

    def index(self, workspace: str) -> None:
        """The hybrid search reads the full-text and vector indexes that their own builds make."""


@contextmanager
def bm25_leg() -> Iterator[None]:
    """Mark the hybrid search's own BM25 leg, in the thread that runs it, so its ``recall()`` runs the scan."""
    token = _IN_LEG.set(True)
    try:
        yield
    finally:
        _IN_LEG.reset(token)


def hybrid_recall_backend(recall_cfg: dict[str, Any]) -> HybridRecallBackend | None:
    """The backend for ``recall.backend = "hybrid"``, or None inside the hybrid search's own BM25 leg."""
    return None if _IN_LEG.get() else HybridRecallBackend(recall_cfg)


def configured_legs(config: object) -> str:
    """The legs that ``recall.backend`` names: ``hybrid`` (BM25 and vector), ``vector`` (vector only), else ``bm25``."""
    recall_cfg = config.get("recall") if isinstance(config, dict) else None
    value = recall_cfg.get("backend") if isinstance(recall_cfg, dict) else None
    return value if value in ("hybrid", "vector") else "bm25"

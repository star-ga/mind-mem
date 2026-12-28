# Copyright 2026 STARGA, Inc.
"""Which reranker put the results of a traced query in their order.

The reranker is a model beside the vector index, so its files are an input of
the search. :mod:`stage_trace_inputs` fingerprints a model that is a folder.
Every other reranker makes the query unverified: a model known only by its
name, an ensemble (its members are known by name, or are a service), and a
model service that reranks the text leg. A reranker that was due and gave no
order is named too, because the search passes over it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest import mock

from .stage_trace import Recorder
from .stage_trace_inputs import reranker_folder


def _problem(backend: Any, active: bool, gave_order: bool) -> str | None:
    """Why the order that the reranker step of *backend* gave cannot be compared, or None."""
    if not active and not backend._cross_encoder_config().get("enabled", False):
        return None  # no reranker is due for this query
    if active and backend._reranker_ensemble_enabled():
        return "a reranker ensemble is on, whose models the run does not fingerprint"
    if not gave_order:
        return "a reranker was due for this query and did not run"
    if reranker_folder(backend._config) is None:
        return "the results were reranked by a model known only by its name, so its files are not fingerprinted"
    return None


@contextmanager
def watched(recorder: Recorder) -> Iterator[None]:
    """Mark *recorder* when a reranker of the search cannot be compared. The search itself is unchanged."""
    from . import _recall_core
    from .cross_encoder_reranker import CrossEncoderReranker
    from .hybrid_recall import HybridBackend

    orders: list[int] = []
    real_order, real_step, real_service = CrossEncoderReranker.rerank, HybridBackend._maybe_cross_encoder_rerank, _recall_core.llm_rerank

    def order(self: Any, *args: Any, **kwargs: Any) -> list[dict]:
        ranked = real_order(self, *args, **kwargs)
        orders.append(len(ranked))
        return ranked

    def step(self: Any, query: str, result: list[dict], limit: int, *, ce_active: bool | None = None, **kwargs: Any) -> list[dict]:
        active = self._cross_encoder_active(self._detect_query_type(query)) if ce_active is None else ce_active
        before = len(orders)
        ranked = real_step(self, query, result, limit, ce_active=active, **kwargs)
        problem = _problem(self, active, len(orders) > before) if result else None
        if problem is not None:
            recorder.mark(problem)
        return ranked

    def service(*args: Any, **kwargs: Any) -> list[dict]:
        recorder.mark("the text leg was reranked by a model service that the run cannot fingerprint")
        return real_service(*args, **kwargs)

    with (
        mock.patch.object(CrossEncoderReranker, "rerank", order),
        mock.patch.object(HybridBackend, "_maybe_cross_encoder_rerank", step),
        mock.patch.object(_recall_core, "llm_rerank", service),
    ):
        yield


__all__ = ["watched"]

# Copyright 2026 STARGA, Inc.
"""The names with an underscore that a search hit may carry out of a door: a closed list, and the step that applies it.

A name with an underscore is a word between the functions of the ranking: a floor that was lifted, a boost that was
given, the leg that found a row. Those marks stay on a hit until the answer leaves, because a later step can read them.
:func:`public_hits` and :func:`public_envelope` run at the exit of a door and take every such name away, apart from
:data:`KEPT`. A new mark is private until it is written there, with its reason, and in ``docs/api-reference.md``.
"""

from __future__ import annotations

import json
from collections.abc import MutableSequence
from typing import Any, TypeVar

__all__ = ["KEPT", "public_envelope", "public_hits"]

#: Name -> why a caller gets it. Every other name that starts with an underscore stays inside.
KEPT: dict[str, str] = {
    "_id": "the id of the block",
    "_source": "the file of the block, as a leg names it",
    "_source_file": "the file of the block, from the workspace root",
    "_source_label": "the corpus list that holds the block",
    "_axis_score": "the fused score of an axis recall, its sort key",
    "_explain": "the parts of the score, when the caller asks for them",
    "_rerank_features": "the features of the reranker, when the caller asks for them",
    "_graph_hop": "the distance in the graph of a block that the graph added",
    "_prefetch": "why a block was added before it was asked for",
    "_tier": "the memory tier of the block",
    "_token_cost": "what a token budget counted for the block",
}

_Hits = TypeVar("_Hits", bound=MutableSequence[Any])


def _is_private(name: object) -> bool:
    return isinstance(name, str) and name.startswith("_") and name not in KEPT


def public_hits(hits: _Hits) -> _Hits:
    """*hits* itself, each hit without its private marks.

    The sequence is changed in place, so what it carries beside the hits (an attestation, a degradation mark) stays. A
    hit with a mark is replaced by a copy: a cache or a caller that holds the same hit keeps it whole.
    """
    for place, hit in enumerate(hits):
        if isinstance(hit, dict) and any(map(_is_private, hit)):
            hits[place] = {name: value for name, value in hit.items() if not _is_private(name)}
    return hits


def public_envelope(raw: str) -> str:
    """The JSON answer *raw* with the hits in its ``results`` made public; *raw* itself when there is nothing to take out."""
    try:
        envelope = json.loads(raw)
    except ValueError:
        return raw
    hits = envelope.get("results") if isinstance(envelope, dict) else None
    if not isinstance(hits, list) or not any(isinstance(hit, dict) and any(map(_is_private, hit)) for hit in hits):
        return raw
    public_hits(hits)
    return json.dumps(envelope, indent=2)

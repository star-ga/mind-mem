"""Review aids for staged relation signals (``mm graph-backfill``).

Moved out of :mod:`mind_mem.graph_ingest`, which re-exports
:func:`attach_source_excerpts`, to keep that module in its size budget.

Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

from typing import Iterable, Optional

__all__ = ["attach_source_excerpts"]

_EXCERPT_MAX_LEN = 160


def attach_source_excerpts(
    workspace: str,
    relations: Iterable[dict],
    *,
    corpus: Optional[list[dict]] = None,
    max_len: int = _EXCERPT_MAX_LEN,
) -> list[dict]:
    """Return copies of *relations* with a bounded ``source_excerpt``.

    HITL review surface: without the source-block text next to a
    pending relation, the operator cannot verify the relation actually
    reflects the block (vs an injected fabrication) before approving.
    The excerpt is whitespace-collapsed and hard-capped at *max_len*
    characters; a missing source block yields an empty string rather
    than an error so the review listing never fails open-ended.

    Input dicts are not mutated — new dicts are returned.
    """
    if corpus is None:
        from . import graph_ingest  # the corpus reader lives there; late import, no cycle

        corpus = graph_ingest._load_corpus(workspace)
    id_to_text: dict[str, str] = {}
    for block in corpus:
        bid = str(block.get("_id") or "").strip()
        if bid and bid not in id_to_text:
            id_to_text[bid] = str(block.get("excerpt") or block.get("content") or block.get("Statement") or "")
    out: list[dict] = []
    for rel in relations:
        text = id_to_text.get(str(rel.get("source_block_id", "")), "")
        excerpt = " ".join(text.split())[: max(0, int(max_len))]
        out.append({**rel, "source_excerpt": excerpt})
    return out

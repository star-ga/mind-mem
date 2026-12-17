# Copyright 2026 STARGA, Inc.
"""Opt-in A/B arm: time order for every question type (default off).

:func:`mind_mem.evidence_packer.pack_evidence` puts hits in time order only for
temporal questions. This arm, turned on with ``config["evidence_time_order"]
== "all"``, keeps the default *selection* (which hits fit the budget, in the
packer's own order for the question type) and then puts that selected set in
time order by DiaID before formatting. It never adds or drops a hit, so a
benchmark can compare the two orders on the same evidence, reported per
question category.

Any other value, or no value, leaves the packer on its default path, and the
packed context is byte-identical to the packer without this module.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

#: Config key and the one value that turns the arm on.
ARM_KEY = "evidence_time_order"
ARM_ON = "all"


def time_order_enabled(config: Mapping[str, Any] | None) -> bool:
    """True only for the exact value ``"all"``; everything else keeps the default."""
    return bool(config) and (config or {}).get(ARM_KEY) == ARM_ON


def _fitting_prefix(hits: list[dict], max_chars: int) -> list[dict]:
    """Hits the raw packers keep: the prefix of *hits* whose lines fit *max_chars*."""
    from .evidence_packer import _format_structured_line

    kept: list[dict] = []
    total = 0
    for r in hits:
        line = _format_structured_line(r)
        if not line:
            continue
        if total + len(line) > max_chars:
            break
        kept.append(r)
        total += len(line)
    return kept


def _time_sorted(hits: list[dict]) -> list[dict]:
    from .evidence_packer import _dia_sort_key

    return sorted(hits, key=_dia_sort_key)


def pack_time_ordered(
    hits: list[dict],
    question: str,
    query_type: str,
    max_chars: int,
    packing_mode: str,
) -> str:
    """Pack *hits* with the default selection, then in time order."""
    from . import evidence_packer as ep

    if query_type == "adversarial" and ep.is_true_adversarial(question):
        query_tokens = set(re.findall(r"[a-z]{2,}", question.lower()))
        by_overlap = sorted(hits, key=lambda r: ep._overlap_score(r, query_tokens), reverse=True)
        selected = _fitting_prefix(by_overlap, max_chars)
        return ep._pack_adversarial(_time_sorted(selected), question, max_chars, keep_order=True)

    if query_type == "temporal":
        ordered = _time_sorted(hits)
    elif query_type == "multi-hop":
        ordered = ep._interleave_by_speaker(hits)
    else:
        ordered = list(hits)

    if packing_mode == "chain_of_note":
        _, kept = ep._chain_of_note_parts(ordered, question, max_chars)
        return ep.format_chain_of_note(_time_sorted(kept), question=question, max_chars=max_chars)

    return ep._pack_structured(_time_sorted(_fitting_prefix(ordered, max_chars)), max_chars)

# Copyright 2026 STARGA, Inc.
"""Id handling for detector findings written by :mod:`mind_mem.intel_scan`.

A finding (``C-``, ``DREF-``) takes the next daily id when the scan starts.
Another scan, or another workspace folder on the same database, may have
taken that id by the time the block is written. The write is create-only
(:func:`mind_mem.block_create.create_block`), so it fails instead of
replacing the other record, and :func:`renumber_findings` gives the findings
that did not land new ids from a fresh read of the store. A finding already
recorded is written no second time: a contradiction by its unordered pair of
signature ids, a drift signal by its name and day.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def contradiction_pair(contradiction):
    """The unordered pair of signature ids that a contradiction is recorded under."""
    return frozenset(str(contradiction[side]["sig"]["id"]) for side in ("sig1", "sig2"))


def recorded_pair(block):
    """The pair of a recorded ``C-`` block, from its two ``Evidence`` items ``<signature id>: <domain>/<modality>``.

    Every version has written those two items in that form, the text
    appender of earlier versions too, so a pair is recognised whichever
    version recorded it. ``None`` for a block with no ``Evidence`` list.
    """
    evidence = block.get("Evidence")
    if not isinstance(evidence, (list, tuple)):
        return None
    return frozenset(str(item).split(": ", 1)[0].strip() for item in evidence)


def drift_key(signal, day):
    """``(signal name, YYYYMMDD)``: a drift signal is recorded once a day."""
    return (str(signal["signal"]), day)


def recorded_drift(block):
    """The key of a recorded ``DREF-`` block: its ``Signal`` and the day in its id ``DREF-<YYYYMMDD>-<n>``."""
    stamp = str(block.get("_id") or "").split("-")
    return (str(block.get("Signal") or ""), stamp[1] if len(stamp) == 3 else "")


def renumber_findings(store: Any, pending: Sequence[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``(finding, copy under a free id)`` for each finding, counting on from the highest stored id of its day."""
    prefix, today = str(pending[0]["_id"]).split("-")[:2]
    stamp = f"{prefix}-{today}-"
    top = 0
    for block in store.get_all(active_only=False):
        tail = str(block.get("_id") or "")[len(stamp) :]
        if str(block.get("_id") or "").startswith(stamp) and tail.isdigit():
            top = max(top, int(tail))
    return [(item, {**item, "_id": f"{stamp}{top + n + 1:03d}"}) for n, item in enumerate(pending)]

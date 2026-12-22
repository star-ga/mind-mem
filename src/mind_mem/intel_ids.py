# Copyright 2026 STARGA, Inc.
"""Id handling for detector findings written by :mod:`mind_mem.intel_scan`.

A finding (``C-``, ``DREF-``) takes the next daily id when the scan starts.
Another scan, or another workspace folder on the same database, may have
taken that id by the time the block is written. The write is create-only
(:func:`mind_mem.block_create.create_block`), so it fails instead of
replacing the other record, and :func:`renumber_findings` gives the findings
that did not land new ids from a fresh read of the store. A finding already
recorded is written no second time: a contradiction by its unordered pair of
decisions with their evidence items, a drift signal by its name and day.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def evidence_item(side):
    """The ``Evidence`` item that the writer records for one side of a contradiction."""
    sig = side["sig"]
    return f"{sig['id']}: {sig.get('domain')}/{sig.get('modality')}"


def contradiction_pair(contradiction):
    """The unordered pair of ``(decision id, evidence item)`` that a contradiction is recorded under.

    The signature ids alone are not unique across decisions, and a signature
    that keeps its id may change its domain or modality, so both the decision
    and the whole evidence item are in the key.
    """
    return frozenset((str(contradiction[s]["decision"]), evidence_item(contradiction[s])) for s in ("sig1", "sig2"))


def recorded_pair(block):
    """The pair of a recorded ``C-`` block: its ``Objects`` and ``Evidence`` items, side by side.

    Every version has written the two decisions and their two evidence items
    ``<signature id>: <domain>/<modality>`` in the same order, the text
    appender of earlier versions too. ``None`` for a block whose two lists
    are missing or of other lengths: it is no recorded pair, so no finding
    is skipped for it.
    """
    objects, evidence = block.get("Objects"), block.get("Evidence")
    if not all(isinstance(v, (list, tuple)) and len(v) == 2 for v in (objects, evidence)):
        return None
    return frozenset((str(o).strip(), str(e).strip()) for o, e in zip(objects, evidence))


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

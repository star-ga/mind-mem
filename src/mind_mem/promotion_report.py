# Copyright 2026 STARGA, Inc.
"""What the promotion ledger of :mod:`mind_mem.model_gate` says: its last events and a summary. Reads only."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def promotion_events(
    *,
    limit: int = 50,
    model_id: str | None = None,
    ledger_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """The most recent persisted promotion / revert events, oldest first."""
    from .model_gate import load_promotion_ledger

    events = load_promotion_ledger(ledger_path).get("events", [])
    if model_id is not None:
        events = [e for e in events if e.get("model_id") == model_id]
    return events[-max(0, int(limit)) :] if limit else []


def promotion_stats(ledger_path: str | Path | None = None) -> dict[str, Any]:
    """Ledger snapshot for MCP observability.

    Deliberately counts-and-ids only: model ids, versions, baselines and
    per-kind event counts. No checkpoint contents, no metadata blobs.
    """
    from .model_gate import WeightRef, load_promotion_ledger

    ledger = load_promotion_ledger(ledger_path)
    models = ledger.get("models", {})
    events = ledger.get("events", [])
    counts: dict[str, int] = {}
    for event in events:
        kind = str(event.get("event", "?"))
        counts[kind] = counts.get(kind, 0) + 1
    return {
        "models": sorted(models.keys()),
        "active": {
            m: ref.as_dict()
            for m, slot in sorted(models.items())
            if isinstance(slot, dict) and (ref := WeightRef.from_dict(slot.get("active"))) is not None
        },
        "candidate_pending": sorted(m for m, slot in models.items() if isinstance(slot, dict) and slot.get("candidate")),
        "rollback_available": sorted(m for m, slot in models.items() if isinstance(slot, dict) and slot.get("rollback")),
        "events": len(events),
        "events_by_kind": dict(sorted(counts.items())),
    }

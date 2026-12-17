"""Persisted weight-promotion ledger: active, candidate and rollback slots plus the event log.

Part of the model load gate. :mod:`mind_mem.model_promotion` holds the promotion
rule that writes here; :mod:`mind_mem.model_gate` re-exports every name of both,
so the historical import path keeps resolving. The ledger file sits beside the
gate registry and uses the same atomic writer.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mind_mem.model_gate_store import _atomic_write_json, _registry_path

# ---------------------------------------------------------------------------
# Weight-promotion ledger — the registry half of ``online_trainer``
# ---------------------------------------------------------------------------
#
# 5.0.1. ``online_trainer.WeightRegistry`` shipped a SECOND registry: active /
# candidate / rollback slots plus a revert log, all in a process-local dict
# behind an ``RLock``, with no test and no persistence. A promotion decision
# that does not survive the process is not an audit trail — a swap that
# regressed recall would be un-reconstructible the moment the daemon
# restarted, which is exactly when an operator goes looking.
#
# Rather than wire that second registry, its semantics are merged into the
# load gate (``model_gate`` and this module), which already owns "which model bytes may mind-mem consume" and
# already has an atomic, path-overridable, tested on-disk ledger.
# ``online_trainer.WeightRegistry`` survives as a thin facade over these
# functions so the historical API keeps resolving, but there is exactly ONE
# implementation of the promotion rule and exactly one place it is written
# down.
#
# The merge also buys a coupling neither half had alone: promotion runs the
# LOAD GATE on the candidate's own bytes (``verify_load_gate``, default on).
# The old registry would happily promote a path that had never been audited,
# which made the gate above bypassable by a single write to the weight
# registry. Fail-closed: no audit, no promotion.

#: Ledger filename, written beside the gate registry.
DEFAULT_PROMOTION_FILENAME = "model_promotions.json"

#: Cap on the retained event log. Preserved from the in-memory deque's
#: ``maxlen``; the oldest events are dropped first.
PROMOTION_EVENT_CAP = 10_000


@dataclass(frozen=True)
class WeightRef:
    """A version-stamped reference to one set of model weights.

    Lives here rather than in ``online_trainer`` because the ledger that
    persists it lives here; ``online_trainer`` re-exports the name so the
    historical import path keeps working.
    """

    model_id: str
    version: str
    path: str
    base_mrr: float
    promoted_at: str = ""
    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "path": self.path,
            "base_mrr": self.base_mrr,
            "promoted_at": self.promoted_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "WeightRef | None":
        """Rebuild from a ledger row; ``None`` when the row is unusable.

        Never raises: a hand-edited or half-written ledger row degrades to
        "no such ref", which every caller already handles, rather than
        taking down the daemon pass that read it.
        """
        if not isinstance(data, dict):
            return None
        try:
            return cls(
                model_id=str(data["model_id"]),
                version=str(data.get("version", "")),
                path=str(data.get("path", "")),
                base_mrr=float(data.get("base_mrr", 0.0)),
                promoted_at=str(data.get("promoted_at", "")),
                metadata=dict(data.get("metadata") or {}),
            )
        except (KeyError, TypeError, ValueError):
            return None


def _promotion_ledger_path(ledger_path: str | Path | None = None) -> Path:
    """Resolve the promotion ledger.

    Explicit argument wins; then ``MIND_MEM_PROMOTION_LEDGER``; otherwise it
    sits beside whatever ``_registry_path`` resolved to, so a test that
    isolates the gate registry isolates the ledger with it and no test can
    write the operator's real one by forgetting a second env var.
    """
    if ledger_path is not None:
        return Path(ledger_path).expanduser().resolve()
    override = os.environ.get("MIND_MEM_PROMOTION_LEDGER", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return _registry_path().parent / DEFAULT_PROMOTION_FILENAME


def _empty_ledger() -> dict[str, Any]:
    return {"models": {}, "events": []}


def load_promotion_ledger(ledger_path: str | Path | None = None) -> dict[str, Any]:
    """Read the ledger; an absent or corrupt file reads as empty.

    Same degradation contract as :func:`_load_registry` — a ledger nobody
    can parse must not be able to stop a promotion decision from being
    made and recorded afresh.
    """
    p = _promotion_ledger_path(ledger_path)
    if not p.is_file():
        return _empty_ledger()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return _empty_ledger()
    if not isinstance(data, dict):
        return _empty_ledger()
    models = data.get("models")
    events = data.get("events")
    return {
        "models": {k: v for k, v in models.items() if isinstance(v, dict)} if isinstance(models, dict) else {},
        "events": [e for e in events if isinstance(e, dict)] if isinstance(events, list) else [],
    }


def _save_promotion_ledger(ledger: dict[str, Any], ledger_path: str | Path | None = None) -> None:
    ledger["events"] = list(ledger.get("events", []))[-PROMOTION_EVENT_CAP:]
    _atomic_write_json(_promotion_ledger_path(ledger_path), ledger)


def _slot(ledger: dict[str, Any], model_id: str) -> dict[str, Any]:
    models = ledger.setdefault("models", {})
    slot = models.get(model_id)
    if not isinstance(slot, dict):
        slot = {"active": None, "candidate": None, "rollback": None}
        models[model_id] = slot
    return slot


def _append_event(ledger: dict[str, Any], event: dict[str, Any]) -> None:
    ledger.setdefault("events", []).append(event)


def register_candidate(ref: WeightRef, *, ledger_path: str | Path | None = None) -> None:
    """Record *ref* as the candidate for its model. Persisted immediately."""
    ledger = load_promotion_ledger(ledger_path)
    _slot(ledger, ref.model_id)["candidate"] = ref.as_dict()
    _save_promotion_ledger(ledger, ledger_path)


def set_active_weights(ref: WeightRef, *, ledger_path: str | Path | None = None) -> None:
    """Record *ref* as the active weights for its model, bypassing the rule.

    This is how a baseline is seeded (an operator declaring what is already
    running), not how a candidate wins — that is :func:`promote_weights`,
    and it is the only path that consults :func:`evaluate_promotion` or the
    load gate.
    """
    ledger = load_promotion_ledger(ledger_path)
    _slot(ledger, ref.model_id)["active"] = ref.as_dict()
    _save_promotion_ledger(ledger, ledger_path)


def active_weights(model_id: str, *, ledger_path: str | Path | None = None) -> WeightRef | None:
    return WeightRef.from_dict(_slot(load_promotion_ledger(ledger_path), model_id).get("active"))


def candidate_weights(model_id: str, *, ledger_path: str | Path | None = None) -> WeightRef | None:
    return WeightRef.from_dict(_slot(load_promotion_ledger(ledger_path), model_id).get("candidate"))


def rollback_weights(model_id: str, *, ledger_path: str | Path | None = None) -> WeightRef | None:
    return WeightRef.from_dict(_slot(load_promotion_ledger(ledger_path), model_id).get("rollback"))


def promotion_events(
    *,
    limit: int = 50,
    model_id: str | None = None,
    ledger_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """The most recent persisted promotion / revert events, oldest first."""
    events = load_promotion_ledger(ledger_path).get("events", [])
    if model_id is not None:
        events = [e for e in events if e.get("model_id") == model_id]
    return events[-max(0, int(limit)) :] if limit else []


def promotion_stats(ledger_path: str | Path | None = None) -> dict[str, Any]:
    """Ledger snapshot for MCP observability.

    Deliberately counts-and-ids only: model ids, versions, baselines and
    per-kind event counts. No checkpoint contents, no metadata blobs.
    """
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

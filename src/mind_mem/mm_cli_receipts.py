# Copyright 2026 STARGA, Inc.
"""Helpers the ``mm`` recall verbs use to name served ids and the serving receipt.

Split out of :mod:`mind_mem.mm_cli`, which imports both names.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _result_ids(results: object) -> list[str]:
    """Return IDs already present in a served result/projection."""
    if not isinstance(results, (list, tuple)):
        return []
    ids: list[str] = []
    for result in results:
        if not isinstance(result, Mapping):
            continue
        block_id = result.get("_id") or result.get("block_id") or result.get("id")
        if block_id is not None:
            ids.append(str(block_id))
    return ids


def _ranked_recall_evidence(results: object) -> dict[str, Any]:
    """Expose the existing receipt without deriving or upgrading evidence."""
    attestation = getattr(results, "attestation", None)
    degraded = getattr(results, "degraded", None)
    if not isinstance(attestation, dict):
        return {
            "status": "unproven",
            "attestation": None,
            "reason": "serving receipt unavailable",
        }
    if degraded is not None or attestation.get("served_proof") != "recorded":
        degraded_reason = degraded.get("reason") if isinstance(degraded, dict) else None
        return {
            "status": "unproven",
            "attestation": attestation,
            "reason": degraded_reason or attestation.get("ledger_error") or "recall result is degraded or unproven",
        }
    return {"status": "recorded", "attestation": attestation}

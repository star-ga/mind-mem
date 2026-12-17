"""Summaries of a statement-level contradiction scan, for the ``scan`` tool.

A partial scan must never read as a clean one: the detector appends a
truncation marker row when it stops early, and these summaries count
real findings only and disclose the coverage of a partial scan. Pure
functions over the detector's output; moved out of
:mod:`mind_mem.mcp.tools.governance` to keep that module in its size budget.

Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

from typing import Any

__all__ = ["contradiction_scan_summary", "incomplete_contradiction_summary"]


def contradiction_scan_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize detector output without counting its truncation marker.

    Complete results retain the pre-SEC03 public shape. A partial result adds
    explicit coverage fields so it cannot be mistaken for a clean scan.
    """
    findings = [result for result in results if not result.get("truncated")]
    summary: dict[str, Any] = {"raw": len(findings), "resolvable": 0}
    marker = next((result for result in results if result.get("truncated") is True), None)
    if marker is None:
        return summary

    blocks_total = marker.get("blocks_total")
    pairs_examined = marker.get("pairs_examined")
    if not isinstance(blocks_total, int) or blocks_total < 0:
        blocks_total = None
    if not isinstance(pairs_examined, int) or pairs_examined < 0:
        pairs_examined = None
    pairs_total = blocks_total * (blocks_total - 1) // 2 if blocks_total is not None else None
    summary.update(
        {
            "complete": False,
            "truncated": True,
            "coverage": {
                "status": "partial",
                "blocks_total": blocks_total,
                "pairs_examined": pairs_examined,
                "pairs_total": pairs_total,
            },
            "reason": str(marker.get("reason") or "contradiction scan stopped before completion"),
        }
    )
    return summary


def incomplete_contradiction_summary(reason: str) -> dict[str, Any]:
    """Return a fail-closed contradiction summary for detector errors."""
    return {
        "raw": 0,
        "resolvable": 0,
        "complete": False,
        "truncated": False,
        "coverage": {"status": "unavailable"},
        "reason": reason,
    }

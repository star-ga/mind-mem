# Copyright 2026 STARGA, Inc.
"""Budget check for the RE.4 receipt matrix (``receipt_matrix.py``).

The budgets live in ``receipt_matrix_budgets.json`` and are fixed before any
scored run. ``check`` returns every miss as one line; no miss means pass.
Percentiles are nearest-rank over every sample, as in the local pilot.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

BUDGETS = Path(__file__).with_name("receipt_matrix_budgets.json")


def _pct(samples: list[float]) -> dict[str, float]:
    """Nearest-rank p50/p95/p99 over every sample."""
    if not samples:
        return {"n": 0}
    ordered = sorted(samples)

    def rank(q: float) -> float:
        return ordered[max(0, min(len(ordered) - 1, int(-(-q * len(ordered) // 1)) - 1))]

    return {"n": len(ordered), "p50": rank(0.50), "p95": rank(0.95), "p99": rank(0.99), "mean": sum(ordered) / len(ordered)}



def check(results: dict[str, Any], budgets: dict[str, Any]) -> list[str]:
    """Every budget miss as one line; an empty list means every budget passed."""
    b, misses = budgets["budgets"], []
    rec = results["recall"]
    ordinary_p95 = rec["ordinary"]["latency_s"]["p95"]
    allowed = max(b["recording_overhead_p95_s"], b["recording_overhead_p95_ratio"] * ordinary_p95)
    if rec["overhead_p95_s"] > allowed:
        misses.append(f"recording overhead p95 {rec['overhead_p95_s']:.4f}s > {allowed:.4f}s")
    if rec["ordinary"]["errors"] or rec["recording"]["errors"]:
        misses.append("recall errors")
    if rec["recording"]["ledger_bytes_per_event"] <= 0:
        misses.append("recording arm recorded nothing; the comparison measured no ledger")
    if rec["recording"]["ledger_bytes_per_event"] > b["logical_bytes_per_event_max"]:
        misses.append("logical ledger bytes per event over budget")
    if results["modes"]["mixed"]["status"] != "locally_consistent":
        misses.append("mixed-mode receipt is not locally consistent")
    if results["live_append"]["inconsistent_exports"] > 0:
        misses.append("an export taken during appends did not verify")
    if results["live_append"]["export_s"]["p95"] > b["occurrence_export_p95_s"]:
        misses.append("live-append occurrence export p95 over budget")
    for rows, entry in results["long"].items():
        limit_bytes = b["snapshot_limit_bytes"]
        if entry["outcome"] == "refused_over_limit":
            if entry["ledger_bytes"] <= limit_bytes:
                misses.append(f"long {rows}: refused under the snapshot limit")
            continue
        if entry["outcome"] != "exported" or entry["status"] != "locally_consistent":
            misses.append(f"long {rows}: not exported and consistent")
            continue
        if entry["ledger_bytes"] > limit_bytes:
            misses.append(f"long {rows}: exported past the snapshot limit (silent truncation risk)")
            continue
        if entry["export_s"]["p95"] > b["export_api_p95_s"] or entry["verify_s"]["p95"] > b["verify_api_p95_s"]:
            misses.append(f"long {rows}: export or verify p95 over budget")
        if entry["package_bytes"] > b["package_max_ratio"] * entry["ledger_bytes"] + b["package_slack_bytes"]:
            misses.append(f"long {rows}: package size over budget")
        if entry["occurrence_package_bytes"] > b["occurrence_package_max_ratio"] * entry["ledger_bytes"] + b["package_slack_bytes"]:
            misses.append(f"long {rows}: occurrence package size over budget")
        if entry["occurrence_verify_status"] != "locally_consistent":
            misses.append(f"long {rows}: occurrence package did not verify")
        for kind in ("warm_process", "cold_process"):
            proc = entry[kind]
            if any(p["status"] != "locally_consistent" for p in proc):
                misses.append(f"long {rows}: {kind} export did not verify")
            if _pct([p["export_s"] + p["verify_s"] for p in proc])["p95"] > b["fresh_process_p95_s"]:
                misses.append(f"long {rows}: {kind} p95 over budget")
            if max(p["peak_rss_kib"] for p in proc) / 1024 > b["peak_rss_mib"]:
                misses.append(f"long {rows}: {kind} peak RSS over budget")
    phys = results["write_amp"].get("ledger_physical_bytes_per_event")
    if phys is not None and phys > b["physical_bytes_per_event_max"]:
        misses.append("physical bytes per recorded event over budget")
    return misses

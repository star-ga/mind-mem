# Copyright 2026 STARGA, Inc.
"""Top-level worker functions for the governed-write concurrency tests.

They live in an importable module (not in a test file) so a ``spawn`` process
pool can import them: each worker is a fresh interpreter with no state shared
with the parent, which is what a second client or a second host looks like.
"""

from __future__ import annotations

from typing import Any


def signal_text(tag: str) -> str:
    return f"We decided that case {tag} keeps its own record of the decision."


def _signal(text: str) -> dict[str, Any]:
    return {
        "line": 1,
        "type": "decision",
        "text": text,
        "pattern": ".*",
        "confidence": "high",
        "priority": "P1",
        "structure": {"tags": ["t"]},
    }


def land_signals_worker(args: tuple[str, str, int, str]) -> list[tuple[str, int]]:
    """``(workspace, writer tag, writes, date)`` -> ``[(text, landed)]`` for each write."""
    from mind_mem.capture import land_signals

    workspace, tag, writes, date = args
    out: list[tuple[str, int]] = []
    for i in range(writes):
        text = signal_text(f"{tag}-{i}")
        out.append((text, len(land_signals(workspace, [_signal(text)], date).landed)))
    return out


def contradiction_worker(args: tuple[str, str, int]) -> int:
    from mind_mem import intel_scan

    workspace, tag, writes = args
    for i in range(writes):

        def side(s: str, i: int = i) -> dict[str, Any]:
            return {"sig": {"id": f"S-{tag}-{i}-{s}", "domain": "d", "modality": "must"}, "decision": f"D-{tag}-{i}-{s}"}

        found = {"severity": "high", "reason": f"contradiction {tag} {i}", "sig1": side("a"), "sig2": side("b")}
        intel_scan.write_contradictions([found], workspace, intel_scan.IntelReport())
    return writes


def proposal_worker(args: tuple[str, int, int]) -> int:
    from mind_mem import intel_scan

    workspace, wid, writes = args
    made = 0
    for i in range(writes):
        drift = [{"signal": "dead_decisions", "evidence": [f"D-20990101-{wid}{i:02d}"]}]
        made += intel_scan.generate_proposals([], drift, workspace, {}, intel_scan.IntelReport())
    return made

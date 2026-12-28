# Copyright 2026 STARGA, Inc.
"""Writers of the gate registry and the promotion ledger that a ``spawn`` pool can import."""

from __future__ import annotations

import os

WRITES = 6


def _start_together(folder: str, workers: int) -> None:
    import time

    with open(os.path.join(folder, f"ready-{os.getpid()}"), "w", encoding="utf-8"):
        pass
    until = time.monotonic() + 60
    while sum(name.startswith("ready-") for name in os.listdir(folder)) < workers and time.monotonic() < until:
        time.sleep(0.002)


def register_worker(args: tuple[str, int, str, int]) -> None:
    ledger, number, folder, workers = args
    from mind_mem.model_gate import WeightRef, register_candidate

    _start_together(folder, workers)
    for i in range(WRITES):
        register_candidate(WeightRef(f"m-{number}-{i}", "v1", "/nowhere", 0.5), ledger_path=ledger)


def gate_worker(args: tuple[str, int, str, int]) -> None:
    registry, number, folder, workers = args
    os.environ["MIND_MEM_GATE_REGISTRY"] = registry
    from mind_mem.model_gate import gate_check

    _start_together(folder, workers)
    for i in range(WRITES):
        assert gate_check(os.path.join(folder, f"model-{number}-{i}"), trust_without_audit=i % 2 == 0).passed


def decision_worker(args: tuple[str, int, str, int]) -> None:
    ledger, number, folder, workers = args
    from mind_mem.model_gate import promote_weights, revert_weights

    _start_together(folder, workers)
    for i in range(WRITES):
        if i % 2:
            revert_weights(f"m-{number}-{i}", reason="measured lower", ledger_path=ledger)
        else:
            promote_weights(f"m-{number}-{i}", candidate_mrr=0.5, ledger_path=ledger)

# Copyright 2026 STARGA, Inc.
"""An erase plan marks only store instances of its own, so a second thread still runs its schema bootstrap.

The plan reads a row store as its schema stands: it sets a flag on the instances that it built for the read. Were one
of them shared, a reader on another thread would skip the bootstrap of a new database while the flag is set.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest
from test_erase_plan_schema_as_it_stands import _Pool, _postgres_workspace, _replicated

from mind_mem import derivation_corpora
from mind_mem.derivation_closure import plan_delete
from mind_mem.storage import get_block_store

SOURCE = "D-20260901-001"


class _WaitingPool(_Pool):
    """The first read says that it started, then waits for *go*."""

    def __init__(self) -> None:
        super().__init__()
        self.reading, self.go = threading.Event(), threading.Event()

    def execute(self, sql: Any, params: tuple = ()) -> None:
        super().execute(sql, params)
        if self.selects == 1:
            self.reading.set()
            assert self.go.wait(30), "the other thread never read"


@pytest.mark.parametrize("replicated", [False, True], ids=["one-store", "replicas"])
def test_a_reader_on_another_thread_runs_its_own_bootstrap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replicated: bool) -> None:
    pool = _WaitingPool()
    ws, bootstraps = _postgres_workspace(tmp_path, monkeypatch, pool)
    if replicated:
        _replicated(ws)
    real, marked = derivation_corpora._rows, []

    def rows(store: Any) -> Any:
        marked.extend(part for part in derivation_corpora._instances(store) if part is not None)
        return real(store)

    monkeypatch.setattr(derivation_corpora, "_rows", rows)
    plan = threading.Thread(target=plan_delete, args=(ws, {SOURCE}))
    plan.start()
    try:
        assert pool.reading.wait(30), "positive control: the plan is inside its read"
        flagged = [part for part in marked if getattr(part, "_schema_ready", False)]
        assert len(flagged) == (3 if replicated else 1), "positive control: the plan marked its instances"
        store = get_block_store(ws)
        mine = [part for part in derivation_corpora._instances(store) if part is not None]
        assert not {id(part) for part in mine} & {id(part) for part in marked}, "the two threads share a store instance"
        assert store.get_all() == []
        assert bootstraps == [id(getattr(store, "_primary", store))], "the reader skipped its bootstrap while the plan was reading"
    finally:
        pool.go.set()
        plan.join(30)
    assert len(bootstraps) == 1, "positive control: the plan ran none"


def test_two_plans_at_one_time_run_no_bootstrap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = _Pool()
    ws, bootstraps = _postgres_workspace(tmp_path, monkeypatch, pool)
    start, faults = threading.Barrier(2), []

    def plan() -> None:
        start.wait(30)
        try:
            for _ in range(20):
                plan_delete(ws, {SOURCE})
        except Exception as exc:  # a fault of a thread is a fault of the test
            faults.append(exc)

    threads = [threading.Thread(target=plan) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert faults == [] and pool.selects == 40 and bootstraps == []

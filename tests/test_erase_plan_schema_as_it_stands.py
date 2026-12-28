# Copyright 2026 STARGA, Inc.
"""An erase plan reads a Postgres store as its schema stands and runs no schema bootstrap.

The plan of a delete scope reads the row store through a new store instance. The
first read of a new Postgres instance runs the schema bootstrap, and that
bootstrap creates a dropped ``deleted_blocks`` journal again. A delete meant to
meet a missing journal (``test_pg_delete_journal_required``) then met a new empty
one and removed the row. Here the driver is a stand-in (no database needed) and
the bootstrap is recorded, not run: the plan runs none while the schema can be
read, and one when it cannot (as the first read of any instance does).
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_governed_delete_stores import _sql_without_psycopg

from mind_mem.governance_gate import evict_gate, get_gate
from mind_mem.init_workspace import init


class _Pool:
    """A stand-in pool: each ``SELECT`` returns no rows, or fails while *failing* is above zero."""

    def __init__(self, failing: int = 0) -> None:
        self.failing = failing
        self.selects = 0

    @contextlib.contextmanager
    def connection(self) -> Iterator["_Pool"]:
        yield self

    @contextlib.contextmanager
    def cursor(self, **_kwargs: Any) -> Iterator["_Pool"]:
        yield self

    def execute(self, sql: Any, params: tuple = ()) -> None:
        assert "SELECT" in str(sql), sql  # the plan only reads
        self.selects += 1
        if self.failing > 0:
            self.failing -= 1
            raise RuntimeError('relation "blocks" does not exist')

    def fetchall(self) -> list[dict[str, Any]]:
        return []


def _postgres_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pool: _Pool) -> tuple[str, list[int]]:
    import mind_mem.block_store_postgres as bsp

    ws = tmp_path / "ws"
    init(str(ws))
    cfg = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
    cfg["block_store"] = {"backend": "postgres", "dsn": "postgresql://unused", "schema": "mm_plan"}
    (ws / "mind-mem.json").write_text(json.dumps(cfg), encoding="utf-8")
    bootstraps: list[int] = []

    def recorded_bootstrap(store: Any) -> None:
        if not store._schema_ready:
            bootstraps.append(id(store))  # the DDL that would run here is what re-creates a dropped journal
            store._schema_ready = True

    monkeypatch.setattr(bsp.PostgresBlockStore, "_ensure_schema", recorded_bootstrap)
    # The pool here has no catalog: a store that was not marked ready goes to the bootstrap, as one without the table does.
    monkeypatch.setattr(bsp.PostgresBlockStore, "_ensure_readable", recorded_bootstrap)
    monkeypatch.setattr(bsp.PostgresBlockStore, "_get_pool", lambda _store: pool)
    monkeypatch.setattr(bsp, "_require_psycopg", lambda: (SimpleNamespace(rows=SimpleNamespace(dict_row=None)), None))
    monkeypatch.setattr(bsp, "_sql", _sql_without_psycopg)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return str(ws), bootstraps


def _delete(ws: str) -> None:
    try:
        with get_gate(ws).admit_delete("D-20260901-001", rationale="schema as it stands", actor="pytest"):
            pass
    finally:
        evict_gate(ws)


def test_the_plan_reads_the_store_and_runs_no_bootstrap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = _Pool()
    ws, bootstraps = _postgres_workspace(tmp_path, monkeypatch, pool)
    _delete(ws)
    assert pool.selects >= 2, "positive control: the plan and the late pass read the row store"
    assert bootstraps == [], "the erase plan ran a schema bootstrap inside the delete scope"


def test_a_schema_that_cannot_be_read_is_bootstrapped_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = _Pool(failing=1)
    ws, bootstraps = _postgres_workspace(tmp_path, monkeypatch, pool)
    _delete(ws)
    assert len(bootstraps) == 1 and pool.failing == 0


class _RowPool(_Pool):
    """A stand-in pool that holds a source, a pending middle block and the active block derived from it."""

    ROWS = (
        {"id": "D-20260901-001", "active": True, "metadata": {"Status": "active"}},
        {"id": "D-20260901-002", "active": False, "metadata": {"Status": "pending", "DerivedFrom": "D-20260901-001"}},
        {"id": "D-20260901-003", "active": True, "metadata": {"Status": "active", "DerivedFrom": "D-20260901-002"}},
    )

    def execute(self, sql: Any, params: tuple = ()) -> None:
        self.active_only = "active = TRUE" in str(sql)
        super().execute(sql, params)

    def fetchall(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.ROWS if row["active"] or not self.active_only]


def test_the_read_after_a_bootstrap_keeps_the_inactive_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.derivation_closure import plan_delete

    pool = _RowPool(failing=1)
    ws, bootstraps = _postgres_workspace(tmp_path, monkeypatch, pool)
    plan = plan_delete(ws, {"D-20260901-001"})
    assert len(bootstraps) == 1 and pool.failing == 0, "positive control: the first read failed and the plan read again"
    assert sorted(plan.reached) == ["D-20260901-002", "D-20260901-003"], "the read after the bootstrap dropped the pending middle block"


def _replicated(ws: str) -> Any:
    from mind_mem.storage import get_block_store

    cfg_path = Path(ws) / "mind-mem.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["block_store"]["replicas"] = ["postgresql://unused-replica-1", "postgresql://unused-replica-2"]
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    store = get_block_store(ws)
    assert type(store).__name__ == "ReplicatedPostgresBlockStore", "positive control: the config builds a replicated store"
    return store


def test_a_replicated_plan_runs_no_bootstrap_on_its_primary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = _Pool()
    ws, bootstraps = _postgres_workspace(tmp_path, monkeypatch, pool)
    _replicated(ws)
    _delete(ws)
    assert pool.selects >= 2, "positive control: the plan and the late pass read the row store"
    assert bootstraps == [], "the erase plan ran a schema bootstrap on the primary inside the delete scope"


def test_the_plan_reads_every_instance_of_a_replicated_store_as_it_stands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.derivation_corpora import _rows

    ws, bootstraps = _postgres_workspace(tmp_path, monkeypatch, _Pool())
    store = _replicated(ws)
    instances = [store._primary, *(rep.store for rep in store._replicas)]
    assert len(instances) == 3 and not any(part._schema_ready for part in instances), "positive control: fresh instances"
    assert _rows(store) == []
    assert all(part._schema_ready for part in instances), "an instance the plan reads through is left to bootstrap"
    assert store.get_all() == [] and bootstraps == [], "a read through a replica of the plan's store ran a bootstrap"


def test_a_replicated_schema_that_cannot_be_read_is_bootstrapped_on_the_primary_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem.derivation_corpora import _rows

    pool = _Pool(failing=1)
    ws, bootstraps = _postgres_workspace(tmp_path, monkeypatch, pool)
    store = _replicated(ws)
    assert _rows(store) == []
    assert bootstraps == [id(store._primary)] and pool.failing == 0
    assert not any(rep.store._schema_ready for rep in store._replicas), "a replica kept a schema flag the failed read set"

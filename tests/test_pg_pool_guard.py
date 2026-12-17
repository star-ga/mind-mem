"""Per-test Postgres schemas must not leave pools, threads or connections behind.

The 5.0.4 Postgres job failed with 163 errors: each test that made its own
schema left one shared pool (4 threads, >= 1 server connection) in the
process registry, until the conftest thread guard tripped and the server
refused clients. These tests hold the two halves of the fix:

* the conftest registers the guard that closes what a test opened;
* the guard's close, run once per simulated test, keeps the thread count
  and the server connection count flat over many fresh schemas, while the
  governed write and read paths call ``get_block_store`` once per operation.

The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import os
import threading
import uuid
from typing import Any

import pytest
from _pg_pool_guard import close_pools_opened_since, registry_snapshot

from mind_mem import block_store_postgres as bsp

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
_TESTS = 12  # simulated tests; the leak is 4 threads and 1 connection each
_OPS = 5  # governed operations per simulated test, each through the factory


class _FakePool:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_the_conftest_registers_the_pool_guard(request: pytest.FixtureRequest) -> None:
    assert "_shut_postgres_pools_the_test_opened" in request.fixturenames


def test_the_guard_closes_only_the_pools_the_test_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    kept, reopened, added = _FakePool(), _FakePool(), _FakePool()
    monkeypatch.setattr(bsp, "_pool_registry", {("dsn", "kept"): kept, ("dsn", "reopened"): _FakePool()})
    before = registry_snapshot()
    bsp._pool_registry[("dsn", "reopened")] = reopened  # same key, a new pool object
    bsp._pool_registry[("dsn", "added")] = added

    assert close_pools_opened_since(before) == [("dsn", "added"), ("dsn", "reopened")]
    assert bsp._pool_registry == {("dsn", "kept"): kept}
    assert (kept.closed, reopened.closed, added.closed) == (False, True, True)


def test_a_stand_in_pool_with_no_close_is_evicted_not_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Recording:  # the shape of the recording stand-ins some pool-option tests register
        pass

    real = _FakePool()
    monkeypatch.setattr(bsp, "_pool_registry", {})
    bsp._pool_registry.update({("dsn", "stand-in"): _Recording(), ("dsn", "real"): real})

    assert close_pools_opened_since({}) == [("dsn", "real"), ("dsn", "stand-in")]
    assert real.closed and bsp._pool_registry == {}


def test_a_failed_close_is_reported_after_every_pool_had_its_close(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Broken(_FakePool):
        def close(self) -> None:
            raise OSError("socket gone")

    other = _FakePool()
    monkeypatch.setattr(bsp, "_pool_registry", {})
    bsp._pool_registry.update({("dsn", "broken"): _Broken(), ("dsn", "other"): other})

    with pytest.raises(RuntimeError, match="broken: OSError"):
        close_pools_opened_since({})
    assert other.closed and bsp._pool_registry == {}


def _server_connections() -> int:
    import psycopg

    with psycopg.connect(_DSN, autocommit=True) as conn:
        sql = "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()"
        row = conn.execute(sql).fetchone()
    return int(row[0]) if row else 0


def _one_test_worth_of_work(root: str) -> None:
    """What one Postgres test does: a fresh schema, governed writes and reads, then DROP SCHEMA."""
    from mind_mem.block_create import stored_digest
    from mind_mem.governance_gate import get_gate
    from mind_mem.init_workspace import init
    from mind_mem.record_integrity import survey
    from mind_mem.storage import get_block_store

    schema = f"guard_{uuid.uuid4().hex[:10]}"
    path = os.path.join(root, schema)
    os.makedirs(path)
    init(path, backend="postgres", dsn=_DSN, schema=schema)
    try:
        for n in range(1, _OPS + 1):
            block: dict[str, Any] = {"_id": f"D-20261207-{n:03d}", "Statement": f"Plan {n}.", "Status": "active", "Date": "2026-12-07"}
            with get_gate(path).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
                get_block_store(path).write_block(block)
            assert get_block_store(path).get_by_id(block["_id"]) is not None
            assert stored_digest(path, block["_id"])
        survey(path)
    finally:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def test_many_fresh_schemas_keep_threads_and_connections_flat(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    pytest.importorskip("psycopg")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")

    threads, connections = [], []
    for _ in range(_TESTS):
        before = registry_snapshot()
        _one_test_worth_of_work(str(tmp_path))
        assert len(close_pools_opened_since(before)) == 1, "one schema, one shared pool, however many store objects"
        threads.append(threading.active_count())
        connections.append(_server_connections())

    # The first simulated test may start lazy helpers; after it nothing may grow.
    assert max(threads[1:]) <= threads[0] + 1, f"threads grew over {_TESTS} schemas: {threads}"
    assert max(connections[1:]) <= connections[0] + 1, f"server connections grew over {_TESTS} schemas: {connections}"

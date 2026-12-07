"""Close the Postgres pools a test opened, so per-test schemas do not pile up.

``storage.get_block_store()`` builds a fresh ``PostgresBlockStore`` per call,
and every one of them shares a process-wide pool keyed by ``(dsn, schema)``
(``block_store_postgres._pool_registry``). That bounds a server to one pool
per schema. A test suite, though, makes a NEW schema per test: each pool it
leaves in the registry keeps four threads and at least one server connection
until the process ends. Measured on the 5.0.4 branch: +4 threads and +1 pool
per Postgres test, until the thread guard tripped (132 above baseline) and the
server refused clients ("too many clients already", max_connections 100).

The guard below snapshots the registry before a test and, after it, closes
and evicts every pool the test added -- the same steps as
``PostgresBlockStore.close()``. Pools that existed before the test are left
alone. When the Postgres module was never imported the guard does nothing.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any

import pytest

_MODULE = "mind_mem.block_store_postgres"


def registry_snapshot() -> dict[tuple[str, str], Any]:
    """The pools registered now, by key; empty when the module is not loaded."""
    bsp = sys.modules.get(_MODULE)
    if bsp is None:
        return {}
    with bsp._pool_registry_lock:
        return dict(bsp._pool_registry)


def close_pools_opened_since(before: dict[tuple[str, str], Any]) -> list[tuple[str, str]]:
    """Close and evict each pool that is not in *before*. Returns the keys closed."""
    bsp = sys.modules.get(_MODULE)
    if bsp is None:
        return []
    with bsp._pool_registry_lock:
        added = {key: pool for key, pool in bsp._pool_registry.items() if before.get(key) is not pool}
        for key in added:
            del bsp._pool_registry[key]
    errors = []
    for key, pool in added.items():  # closed outside the lock: a close callback must not deadlock on it
        close = getattr(pool, "close", None)
        if close is None:  # a test's stand-in pool with no close holds no connection or thread: evicting it is enough
            continue
        try:
            close()
        except Exception as exc:  # report every failure, after every pool had its close
            errors.append(f"{key[1]}: {exc!r}")
    if errors:
        raise RuntimeError(f"could not close the Postgres pools a test opened: {'; '.join(errors)}")
    return sorted(added)


@pytest.fixture(autouse=True)
def _shut_postgres_pools_the_test_opened() -> Iterator[None]:
    """Sorts after ``_fail_on_leaked_threads``: set up later, so torn down before the thread check."""
    before = registry_snapshot()
    yield
    close_pools_opened_since(before)

# Copyright 2026 STARGA, Inc.
"""A ``ConnectionManager`` dropped without ``close()`` releases its descriptors at once, not at the next cyclic collection.

A ``sqlite3.Connection`` holds a reference cycle through its own statement cache, so a connection that nobody closes is
freed only when the cyclic collector runs. Every ``recall`` built a ``BlockMetadataManager`` and never closed it: each
call left six descriptors (``block_meta.db``, ``-wal``, ``-shm``, for the read and the write connection) until a full
collection. A run of many recalls with few collections (the flag-composition matrix in one process) ran out of
descriptors ("Too many open files") under a soft limit of 1024. Each test here runs with the collector off, so only a
prompt close can pass it.
"""

from __future__ import annotations

import gc
import os
import shutil
import sys
from collections.abc import Iterator

import pytest

from mind_mem.connection_manager import ConnectionManager

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc/self/fd to count descriptors")


def _open_on(prefix: str) -> list[str]:
    """Descriptors of this process on files whose path starts with *prefix* (the db and its sidecars)."""
    out = []
    for name in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{name}")
        except OSError:
            continue
        if target.startswith(prefix):
            out.append(target)
    return out


@pytest.fixture
def collector_off() -> Iterator[None]:
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.collect()


def _use(db: str) -> None:
    mgr = ConnectionManager(db)
    with mgr.write_lock:
        conn = mgr.get_write_connection()
        conn.execute("CREATE TABLE IF NOT EXISTS t (x INTEGER)")
        conn.commit()
    mgr.get_read_connection().execute("SELECT count(*) FROM t").fetchone()
    assert _open_on(db), "positive control: the manager holds no descriptor"


def test_a_dropped_manager_closes_its_connections_with_the_collector_off(tmp_path, collector_off) -> None:
    db = str(tmp_path / "x.db")
    _use(db)  # the manager is dropped when _use returns
    assert _open_on(db) == [], "a dropped ConnectionManager kept its descriptors until a cyclic collection"


def test_a_manager_closed_by_hand_is_not_closed_twice(tmp_path, collector_off) -> None:
    db = str(tmp_path / "y.db")
    mgr = ConnectionManager(db)
    mgr.get_read_connection()
    mgr.close()
    del mgr  # the drop runs the same close again: idempotent, nothing raises
    assert _open_on(db) == []


def test_recall_leaves_no_descriptor_on_its_block_metadata_store(tmp_path, collector_off, monkeypatch) -> None:
    sys.path.insert(0, os.path.dirname(__file__))
    import test_flag_composition as composition

    from mind_mem._recall_core import recall

    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    gc.enable()
    master = composition._build_master(str(tmp_path / "master"), persist_world=False)
    gc.collect()
    gc.disable()
    for i in range(3):
        ws = str(tmp_path / f"ws{i}")
        shutil.copytree(master, ws)
        assert recall(ws, composition.QUERY, limit=10), "positive control: the recall returned nothing"
        assert os.path.isfile(os.path.join(ws, ".mind-mem", "block_meta.db")), "positive control: no block metadata store"
        left = _open_on(os.path.join(ws, ".mind-mem", "block_meta.db"))
        assert left == [], f"recall {i} left {len(left)} descriptor(s) on its block metadata store: {left}"

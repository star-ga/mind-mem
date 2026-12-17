# Copyright 2026 STARGA, Inc.
"""Concurrent writers never lose or replace a governed record.

N writers, M writes each, to ONE store: afterwards exactly N*M distinct
records exist, each with the content its writer sent, and the count the
writers were told equals the records that exist. The writers are real
processes (``spawn``: no state shared with the parent) as well as threads,
and on Postgres they also use two workspace folders over one database, which
is what two clients or two hosts look like (a per-folder file lock does not
serialise those).

The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it; the
Postgres CI job selects this file because it names that variable.
"""

from __future__ import annotations

import collections
import json
import multiprocessing
import os
import re
import threading
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pytest
from _write_workers import contradiction_worker, land_signals_worker, proposal_worker, signal_text

from mind_mem.init_workspace import init

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
_DATE = "2026-12-04"
_WRITERS, _WRITES = 4, 5
_SPAWN = multiprocessing.get_context("spawn")


def _workspace(base, backend: str, schema: str | None, name: str = "ws") -> str:
    path = str(base / name)
    os.makedirs(path, exist_ok=True)
    if backend == "postgres":
        init(path, backend="postgres", dsn=_DSN, schema=schema)
        from mind_mem.storage import get_block_store

        get_block_store(path)._ensure_schema()  # one writer creates the schema; first use by many at once is a separate matter
    else:
        init(path)
    return path


def _records(workspace: str, prefix: str) -> list[dict]:
    from mind_mem.storage import get_block_store

    store = get_block_store(workspace)
    try:
        return [b for b in store.get_all(active_only=False) if str(b.get("_id", "")).startswith(prefix)]
    finally:
        close = getattr(store, "close", None)
        if close:
            close()


@pytest.fixture
def backend_and_schema(request):
    backend = request.param
    if backend == "postgres":
        if not _DSN:
            pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
        pytest.importorskip("psycopg")
        schema = f"t_{uuid.uuid4().hex[:10]}"
        yield backend, schema
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
    else:
        yield backend, None


_BACKENDS = pytest.mark.parametrize("backend_and_schema", ["markdown", "postgres"], indirect=True)


def _assert_all_landed(workspace: str, results: list[tuple[str, int]]) -> None:
    blocks = _records(workspace, "SIG-")
    ids = [str(b["_id"]) for b in blocks]
    assert len(ids) == len(set(ids)) == _WRITERS * _WRITES, "a record is missing or an id repeats"
    assert sum(landed for _, landed in results) == len(blocks), "the count writers were told differs from the records that exist"
    stored = collections.Counter(str(b.get("Excerpt", "")) for b in blocks)
    for text, _ in results:
        assert stored[text] == 1, f"record for {text!r} is missing or doubled"


@_BACKENDS
def test_processes_on_one_folder_keep_every_record(tmp_path, backend_and_schema) -> None:
    backend, schema = backend_and_schema
    ws = _workspace(tmp_path, backend, schema)
    jobs = [(ws, f"p{w}", _WRITES, _DATE) for w in range(_WRITERS)]
    with ProcessPoolExecutor(max_workers=_WRITERS, mp_context=_SPAWN) as pool:
        results = [r for batch in pool.map(land_signals_worker, jobs) for r in batch]
    _assert_all_landed(ws, results)


@_BACKENDS
def test_threads_on_one_folder_keep_every_record(tmp_path, backend_and_schema) -> None:
    backend, schema = backend_and_schema
    ws = _workspace(tmp_path, backend, schema)
    land_signals_worker((ws, "warm", 0, _DATE))  # import the lazy modules once, so threads do not race on first import
    jobs = [(ws, f"t{w}", _WRITES, _DATE) for w in range(_WRITERS)]
    with ThreadPoolExecutor(max_workers=_WRITERS) as pool:
        results = [r for batch in pool.map(land_signals_worker, jobs) for r in batch]
    _assert_all_landed(ws, results)


def test_processes_on_two_folders_of_one_postgres_keep_every_record(tmp_path) -> None:
    """Two folders share no file lock; only the store can keep their ids apart."""
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    pytest.importorskip("psycopg")
    schema = f"t_{uuid.uuid4().hex[:10]}"
    try:
        wss = [_workspace(tmp_path, "postgres", schema, name) for name in ("folder_a", "folder_b")]
        jobs = [(wss[w % 2], f"f{w}", _WRITES, _DATE) for w in range(_WRITERS)]
        with ProcessPoolExecutor(max_workers=_WRITERS, mp_context=_SPAWN) as pool:
            results = [r for batch in pool.map(land_signals_worker, jobs) for r in batch]
        _assert_all_landed(wss[0], results)
    finally:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


@_BACKENDS
def test_processes_keep_every_contradiction_record(tmp_path, backend_and_schema) -> None:
    backend, schema = backend_and_schema
    ws = _workspace(tmp_path, backend, schema)
    jobs = [(ws, f"c{w}", 3) for w in range(_WRITERS)]
    with ProcessPoolExecutor(max_workers=_WRITERS, mp_context=_SPAWN) as pool:
        attempted = sum(pool.map(contradiction_worker, jobs))
    blocks = _records(ws, "C-")
    assert len({b["_id"] for b in blocks}) == len(blocks) == attempted
    assert len({str(b.get("Statement")) for b in blocks}) == attempted


def test_processes_give_every_scan_proposal_its_own_id(tmp_path) -> None:
    ws = _workspace(tmp_path, "markdown", None)
    cfg_path = os.path.join(ws, "mind-mem.json")
    with open(cfg_path, encoding="utf-8") as handle:
        cfg = json.load(handle)
    cfg["proposal_budget"] = {"per_run": 5, "per_day": 1000, "backlog_limit": 1000}
    with open(cfg_path, "w", encoding="utf-8") as handle:
        json.dump(cfg, handle)
    with ProcessPoolExecutor(max_workers=_WRITERS, mp_context=_SPAWN) as pool:
        made = sum(pool.map(proposal_worker, [(ws, w, _WRITES) for w in range(_WRITERS)]))
    text = ""
    for name in ("DECISIONS_PROPOSED.md", "TASKS_PROPOSED.md", "EDITS_PROPOSED.md"):
        path = os.path.join(ws, "intelligence", "proposed", name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                text += handle.read()
    ids = re.findall(r"^ProposalId: (P-\d{8}-\d{3})$", text, re.MULTILINE)
    assert len(ids) == len(set(ids)) == made == _WRITERS * _WRITES


def test_signal_text_helper_is_distinct_per_tag() -> None:
    assert signal_text("a-1") != signal_text("a-2")


def test_the_scan_holds_the_proposal_file_lock_while_it_picks_and_writes_ids(tmp_path, monkeypatch) -> None:
    """The lock every other proposal id door holds is held for the whole pick-and-write."""
    from mind_mem import intel_scan
    from mind_mem.mind_filelock import FileLock, LockTimeout

    ws = _workspace(tmp_path, "markdown", None)
    lock_path = os.path.join(ws, "intelligence", "proposed", "EDITS_PROPOSED.md")
    seen: list[str] = []

    def probe(*_args, **_kwargs) -> int:
        def other_writer() -> None:
            try:
                FileLock(lock_path, timeout=0.3).acquire()
                seen.append("acquired")
            except LockTimeout:
                seen.append("blocked")

        thread = threading.Thread(target=other_writer)
        thread.start()
        thread.join()
        return 0

    monkeypatch.setattr(intel_scan, "_generate_proposals", probe)
    intel_scan.generate_proposals([], [], ws, {}, intel_scan.IntelReport())
    assert seen == ["blocked"]

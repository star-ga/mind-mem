# Copyright 2026 STARGA, Inc.
"""Records and id counters survive a restart; a store written by 5.0.3 opens unchanged.

* Restart: records written by one process are all there for the next, and the
  next process takes the next id, never one already used.
* Migration: a store in which one id had been replaced (the 5.0.3 shape: one
  block under an id that was written three times) opens under this code with
  no data change, no id reuse, and the old id still resolving. The public
  MCP tool, parameter and ``mm`` verb names of 5.0.3 are all still served.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from mind_mem.enums import IngestTier
from mind_mem.init_workspace import init

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
_TESTS = Path(__file__).resolve().parent


@pytest.fixture(params=["markdown", "postgres"])
def ws(request, tmp_path):
    path = str(tmp_path / "ws")
    os.makedirs(path)
    schema = None
    if request.param == "postgres":
        if not _DSN:
            pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
        pytest.importorskip("psycopg")
        schema = f"t_{uuid.uuid4().hex[:10]}"
        init(path, backend="postgres", dsn=_DSN, schema=schema)
    else:
        init(path)
    yield path
    if schema:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _fresh_process(ws: str, tag: str, count: int) -> list[str]:
    done = subprocess.run(
        [sys.executable, str(_TESTS / "_restart_worker.py"), ws, tag, str(count)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        cwd=str(_TESTS),
    )
    return list(json.loads(done.stdout.strip().splitlines()[-1]))


def _held(ws: str) -> dict[str, dict]:
    from mind_mem.storage import get_block_store

    store = get_block_store(ws)
    try:
        return {str(b["_id"]): b for b in store.get_all(active_only=False) if str(b["_id"]).startswith("SIG-")}
    finally:
        close = getattr(store, "close", None)
        if close:
            close()


def test_records_and_counter_survive_restarts(ws) -> None:
    first = _fresh_process(ws, "a", 2)
    second = _fresh_process(ws, "b", 2)
    third = _fresh_process(ws, "c", 2)
    ids = first + second + third
    assert ids == [f"SIG-20261204-{n:03d}" for n in range(1, 7)]
    assert sorted(_held(ws)) == sorted(ids)


def _write_replaced_id(ws: str) -> dict:
    """The 5.0.3 shape: three writes under one id, so one block of the last content remains."""
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    store = get_block_store(ws)
    for n in range(3):
        block = {
            "_id": "SIG-20261204-001",
            "Date": "2026-12-04",
            "Type": "auto-capture-decision",
            "Status": "pending",
            "Excerpt": f"legacy statement {n}",
            "ContentHash": f"{n:02d}" * 8,
        }
        with get_gate(ws).admit_batch(
            action="WRITE",
            batch_id="capture-20261204",
            block_ids=["SIG-20261204-001"],
            content=f"legacy statement {n}",
            tier=IngestTier.AUTO_CAPTURE,
            actor="capture",
            target_file=os.path.join(ws, "intelligence", "SIGNALS.md"),
        ):
            store.write_block(block)
    close = getattr(store, "close", None)
    if close:
        close()
    return _held(ws)


def test_a_store_with_a_replaced_id_opens_unchanged_and_never_reuses_an_id(ws) -> None:
    before = _write_replaced_id(ws)
    assert list(before) == ["SIG-20261204-001"]

    new_ids = _fresh_process(ws, "after", 2)

    assert new_ids == ["SIG-20261204-002", "SIG-20261204-003"]
    after = _held(ws)
    assert after["SIG-20261204-001"]["Excerpt"] == before["SIG-20261204-001"]["Excerpt"] == "legacy statement 2"
    assert after["SIG-20261204-001"]["ContentHash"] == before["SIG-20261204-001"]["ContentHash"]
    assert sorted(after) == ["SIG-20261204-001", "SIG-20261204-002", "SIG-20261204-003"]


def test_every_public_name_of_5_0_3_is_still_served() -> None:
    from write_class.fixture_parts import load_parts

    from mind_mem import mm_cli
    from mind_mem.mcp.server import mcp

    pinned = load_parts(str(_TESTS / "fixtures" / "public_names_5_0_3"))  # parts of at most 400 lines (N12)
    served = {t.name: set((t.parameters or {}).get("properties", {})) for t in asyncio.run(mcp.list_tools())}
    missing_tools = sorted(set(pinned["tools"]) - set(served))
    missing_params = sorted(f"{n}.{p}" for n, params in pinned["tools"].items() if n in served for p in params if p not in served[n])
    import argparse

    verbs: set[str] = set()
    for action in mm_cli.build_parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            verbs |= set(action.choices)
    assert not missing_tools, f"MCP tools removed: {missing_tools}"
    assert not missing_params, f"MCP tool parameters removed: {missing_params}"
    assert not sorted(set(pinned["verbs"]) - verbs), f"mm verbs removed: {sorted(set(pinned['verbs']) - verbs)}"

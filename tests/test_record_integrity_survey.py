# Copyright 2026 STARGA, Inc.
"""``mm record-integrity`` shows where a stored record was replaced, and changes nothing.

The survey compares the audit trail (a write scope that landed one id more
than once) and, where the backend keeps them, each block's created and
updated times. A store whose ids were each claimed once reports nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid

import pytest

from mind_mem import mm_cli
from mind_mem.enums import IngestTier
from mind_mem.init_workspace import init

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
_ID = "SIG-20261204-001"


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


def _write_same_id(ws: str, times: int) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    store = get_block_store(ws)
    for n in range(times):
        if n:
            time.sleep(0.05)  # the store's own clock must show a later update
        block = {
            "_id": _ID,
            "Date": "2026-12-04",
            "Type": "t",
            "Status": "pending",
            "Excerpt": f"statement {n}",
            "ContentHash": f"{n:02d}" * 8,
        }
        with get_gate(ws).admit_batch(
            action="WRITE",
            batch_id="capture-20261204",
            block_ids=[_ID],
            content=f"statement {n}",
            tier=IngestTier.AUTO_CAPTURE,
            actor="capture",
            target_file=os.path.join(ws, "intelligence", "SIGNALS.md"),
        ):
            store.write_block(block)
    close = getattr(store, "close", None)
    if close:
        close()


def _survey(ws: str, capsys) -> tuple[int, dict]:
    code = mm_cli.main(["record-integrity", ws, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _tree_digest(ws: str) -> str:
    digest = hashlib.sha256()
    for root, _dirs, files in sorted(os.walk(ws)):
        for name in sorted(files):
            path = os.path.join(root, name)
            if name.endswith((".lock", "-shm", "-wal")) or "/.mind-mem" in path:
                continue
            digest.update(path.encode())
            with open(path, "rb") as handle:
                digest.update(handle.read())
    return digest.hexdigest()


def test_an_id_written_three_times_is_reported_by_day_and_id(ws, capsys) -> None:
    _write_same_id(ws, 3)
    code, report = _survey(ws, capsys)
    assert code == 1
    kinds = {(f["id"], f["kind"]) for f in report["findings"]}
    assert (_ID, "landed_more_than_once") in kinds
    landed = next(f for f in report["findings"] if f["kind"] == "landed_more_than_once")
    assert landed["landings"] == 3 and landed["day"] == "20261204"
    assert report["days"]["20261204"] >= 1
    if report["store_keeps_times"]:
        assert (_ID, "rewritten_after_create") in kinds


def test_ids_that_were_each_claimed_once_report_nothing(ws, capsys) -> None:
    from mind_mem.capture import land_signals

    land_signals(
        ws, [{"line": 1, "type": "decision", "text": f"We decided case {i} stands.", "pattern": ".*"} for i in range(3)], "2026-12-04"
    )
    code, report = _survey(ws, capsys)
    assert code == 0 and report["candidates"] == 0 and report["blocks_read"] >= 3


def test_the_survey_changes_nothing(ws, capsys) -> None:
    _write_same_id(ws, 2)
    before = _tree_digest(ws)
    _survey(ws, capsys)
    assert _tree_digest(ws) == before


def test_a_missing_workspace_is_an_error_not_a_clean_report(tmp_path, capsys) -> None:
    assert mm_cli.main(["record-integrity", str(tmp_path / "nowhere")]) == 2
    assert "no workspace" in capsys.readouterr().err


def _claim_twice(ws: str, verb: str) -> None:
    """Two scopes claim one id with the create-only write; the second finds it taken."""
    from mind_mem.block_create import BlockExistsError, create_block
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    store = get_block_store(ws)
    for n in range(2):
        block = {
            "_id": _ID,
            "Date": "2026-12-04",
            "Type": "t",
            "Status": "pending",
            "Excerpt": f"statement {n}",
            "ContentHash": f"{n:02d}" * 8,
        }
        with get_gate(ws).admit_batch(
            action=verb,
            batch_id="capture-20261204",
            block_ids=[_ID],
            content=f"statement {n}",
            tier=IngestTier.AUTO_CAPTURE,
            actor="capture",
            target_file=os.path.join(ws, "intelligence", "SIGNALS.md"),
        ):
            try:
                create_block(store, block)
            except BlockExistsError:
                assert n == 1
    assert store.get_by_id(_ID)["Excerpt"] == "statement 0"


def test_a_claim_that_found_its_id_taken_is_not_listed_as_a_landing(ws, capsys) -> None:
    _claim_twice(ws, "WRITE")
    code, report = _survey(ws, capsys)
    assert code == 0 and report["candidates"] == 0, report["findings"]


def test_a_refused_claim_leaves_no_landing_in_its_scope_record(ws) -> None:
    from mind_mem.block_create import BlockExistsError, create_block
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    store = get_block_store(ws)
    with get_gate(ws).admit_batch(
        action="WRITE",
        batch_id="b",
        block_ids=[_ID],
        content="c",
        tier=IngestTier.AUTO_CAPTURE,
        actor="t",
        target_file=os.path.join(ws, "x"),
    ) as receipt:
        create_block(store, {"_id": _ID, "Type": "t", "Status": "pending", "Excerpt": "first"})
        with pytest.raises(BlockExistsError):
            create_block(store, {"_id": _ID, "Type": "t", "Status": "pending", "Excerpt": "second"})
        assert receipt.landings.block_ids == (_ID,)  # the first landing stands; the refused claim added none


@pytest.mark.parametrize("verb", ["CONTRADICT", "DRIFT"])
def test_an_id_replaced_under_a_finding_scope_is_reported(ws, capsys, verb) -> None:
    _write_same_id_under(ws, verb, 3)
    code, report = _survey(ws, capsys)
    assert code == 1
    landed = next(f for f in report["findings"] if f["kind"] == "landed_more_than_once")
    assert landed["id"] == _ID and landed["landings"] == 3


def _write_same_id_under(ws: str, verb: str, times: int) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    store = get_block_store(ws)
    for n in range(times):
        with get_gate(ws).admit_batch(
            action=verb,
            batch_id="scan",
            block_ids=[_ID],
            content=f"finding {n}",
            tier=IngestTier.AUTO_CAPTURE,
            actor="intel_scan",
            target_file=os.path.join(ws, "intelligence", "SIGNALS.md"),
        ):
            store.write_block({"_id": _ID, "Date": "2026-12-04", "Type": "t", "Status": "pending", "Excerpt": f"finding {n}"})

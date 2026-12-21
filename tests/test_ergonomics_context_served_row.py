# Copyright 2026 STARGA, Inc.
"""The served-set row a ``build_context`` bundle writes (``v4.agent_ergonomics``).

A bundle's row holds the ids served, in order, the governed head and the day.
Four properties bind it:

1. No row of this door can stand in for a recall run: its request digest has
   its own tag and its pipeline hash names this door, not a recall setup.
2. The anchor is the resolved governed head, or there is no row.
3. At most one row per call, named in the bundle by the four ledger keys, with
   the row's day; empty, opted-out and switched-off calls behave as stated.
4. A ledger lock held by another process does not stall the served server.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
from _ergonomics_ws import make_workspace, set_flag, workspace_env

os.environ.setdefault("HF_HUB_OFFLINE", "1")

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
URI = "memory://topic/billing"
KEYS = ("served_seq", "served_row_hash", "served_proof", "ledger_error")


@pytest.fixture
def ws(tmp_path: Path):
    from mind_mem.governance_gate import evict_gate

    workspace = make_workspace(tmp_path)
    yield workspace
    evict_gate(workspace)


def _call(workspace: str, uri: str = URI, depth: int = 2, limit: int = 20) -> dict:
    from mind_mem.mcp.tools.ergonomics import build_context

    with workspace_env(workspace):
        return json.loads(build_context(uri=uri, depth=depth, limit=limit))


def _canonical(uri: str = URI, depth: int = 2, limit: int = 20) -> bytes:
    """The request as canonical JSON, written out here and not taken from the tool."""
    return json.dumps({"depth": depth, "limit": limit, "tool": "build_context", "uri": uri}, sort_keys=True, separators=(",", ":")).encode()


def _expected_digest(uri: str = URI, depth: int = 2, limit: int = 20) -> str:
    """SHA-256 of ``MM_BUILD_CONTEXT_REQUEST_v1 NUL <canonical request> NUL``, built by hand."""
    import hashlib

    return hashlib.sha256(b"MM_BUILD_CONTEXT_REQUEST_v1\x00" + _canonical(uri, depth, limit) + b"\x00").hexdigest()


def _rows(workspace: str) -> tuple:
    from mind_mem.served_ledger import read_served_runs

    return read_served_runs(workspace)


def _governed_write(workspace: str, block_id: str) -> None:
    from mind_mem.enums import IngestTier
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    block = {"_id": block_id, "Date": "2026-12-01", "Status": "pending", "Scope": "global", "Statement": "Billing is audited monthly.",
             "Rationale": "governed", "Supersedes": "none", "Tags": "billing", "Sources": "none"}  # fmt: skip
    payload = json.dumps(block, sort_keys=True)
    with get_gate(workspace).admit_block("WRITE", block_id, payload, tier=IngestTier.AUTO_CAPTURE, actor="tester"):
        get_block_store(workspace).write_block(block)


# --- P1: no row of this door can stand in for a recall run ---------------------------------


def test_p1_the_request_digest_has_its_own_tag(ws: str) -> None:
    import hashlib

    from mind_mem.recall_digests import query_hash

    _call(ws)
    row = _rows(ws)[-1]
    canonical = _canonical().decode()
    assert row.query_hash not in (query_hash(URI), query_hash(canonical))  # never a recall's query digest of the same text
    assert row.query_hash != hashlib.sha256(b"MM_QUERY_v1\x00" + _canonical() + b"\x00").hexdigest()
    assert row.query_hash == _expected_digest()
    # A known answer, so a change of the tag or the framing is seen even if both sides move together.
    assert _expected_digest() == "8443237f08243eb6f58ce77cab2e96bfb3d714b1828ef543e048f73fd342310d"


def test_p1_the_request_digest_binds_every_request_field(ws: str) -> None:
    from mind_mem.recall_digests import run_id

    requests = [(URI, 1, 20), (URI, 2, 20), (URI, 2, 21), ("memory://entity/billing", 2, 20)]
    rows = []
    for uri, depth, limit in requests:
        _call(ws, uri, depth, limit)
        rows.append(_rows(ws)[-1])
    assert rows[0].ids == rows[1].ids == rows[2].ids, "positive control: equal ids, so only the request tells the rows apart"
    assert [row.query_hash for row in rows] == [_expected_digest(*request) for request in requests]
    assert len({row.query_hash for row in rows}) == len(requests)
    assert len({run_id(query_hash=r.query_hash, served_digest=r.served_digest, pipeline_hash=r.pipeline_hash) for r in rows}) == len(
        requests
    )
    assert len({row.run_id for row in rows}) == len(requests)


def test_p1_the_pipeline_hash_names_this_door_not_a_recall_setup(ws: str) -> None:
    from mind_mem.pipeline_hash import current_pipeline_hash

    _call(ws)
    row = _rows(ws)[-1]
    assert row.pipeline_hash != current_pipeline_hash(ws)
    from mind_mem.mcp.tools.ergonomics import composition_hash

    assert row.pipeline_hash == composition_hash()


def _recall_attestation(workspace: str, row, text: str) -> dict:
    from mind_mem.pipeline_hash import current_pipeline_hash
    from mind_mem.recall_attestation import build_recall_attestation

    return build_recall_attestation(
        legs_ran=(), legs_degraded=(), config_hash=current_pipeline_hash(workspace), degraded=None, index_anchor=row.index_anchor,
        result_count=len(row.ids), query=text, served_ids=tuple(row.ids), scoring_instant=row.scoring_instant,
    ).to_dict()  # fmt: skip


def test_p1_one_text_as_goal_and_as_recall_query_gives_two_run_ids(ws: str) -> None:
    from mind_mem.pipeline_hash import current_pipeline_hash
    from mind_mem.recall_digests import query_hash, served_set_digest
    from mind_mem.served_ledger import run_id

    _call(ws)
    row = _rows(ws)[-1]
    assert row.ids, "positive control: equal served ids need a non-empty bundle"
    recall_run = run_id(query_hash=query_hash(URI), served_digest=served_set_digest(row.ids), pipeline_hash=current_pipeline_hash(ws))
    assert row.run_id != recall_run


def test_p1_a_recall_attestation_does_not_replay_against_a_bundle_row(ws: str) -> None:
    from mind_mem.replay_check import VERDICT_NOT_RECORDED, replay_check

    _call(ws)
    rows = _rows(ws)
    assert len(rows) == 1
    verdict = replay_check(ws, _recall_attestation(ws, rows[0], URI))
    assert verdict.chain_ok and verdict.verdict == VERDICT_NOT_RECORDED, verdict


# --- P2: the anchor is the resolved governed head or there is no row -----------------------


def test_p2_a_written_row_passes_the_cross_ledger_check(ws: str) -> None:
    from mind_mem.cross_ledger import reconcile
    from mind_mem.recall_attestation import GENESIS_ANCHOR, resolve_index_anchor

    _governed_write(ws, "D-20261201-009")
    _call(ws)
    row = _rows(ws)[-1]
    anchor = resolve_index_anchor(ws)
    assert anchor.resolved and anchor.anchor != GENESIS_ANCHOR, "positive control: the governed write moved the head"
    assert row.index_anchor == anchor.anchor
    report = reconcile(ws)
    assert report.served_rows == 1 and report.chain_entries >= 1
    assert report.unresolved_anchors == (), report.reasons


def test_p2_an_unreadable_governed_head_gives_no_row_and_says_unproven(ws: str) -> None:
    _governed_write(ws, "D-20261201-009")
    db = Path(ws, "memory", "hash_chain_v2.db")
    db.unlink()
    db.mkdir()  # present, and not a ledger: the head cannot be read
    before = len(_rows(ws))
    served = _call(ws)["served"]
    assert len(_rows(ws)) == before
    assert served["served_proof"] == "unproven" and served["served_seq"] is None and served["served_row_hash"] is None
    assert served["ledger_error"] == "governed head path is not a regular file", served
    assert all(key in served for key in KEYS)


# --- P3: one row per call, named by the bundle ---------------------------------------------


def test_p3_the_bundle_names_its_one_row_with_the_four_keys(ws: str) -> None:
    from mind_mem.served_ledger import row_hash

    for n in (1, 2):
        bundle = _call(ws)
        rows = _rows(ws)
        assert len(rows) == n
        assert list(rows[-1].ids) == [b["id"] for b in bundle["blocks"]]
        served = bundle["served"]
        assert all(key in served for key in KEYS)
        assert (served["served_seq"], served["served_row_hash"], served["served_proof"], served["ledger_error"]) == (
            rows[-1].seq, row_hash(rows[-1]), "recorded", None,
        )  # fmt: skip


def test_p3_the_bundle_day_is_the_row_day_from_one_clock_read(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import scoring_instant

    reads = iter(date(2026, 12, day) for day in range(1, 29))
    monkeypatch.setattr(scoring_instant, "_read_utc_today", lambda: next(reads))
    served = _call(ws)["served"]
    row = _rows(ws)[-1]
    assert served["scoring_instant"] == row.scoring_instant == "2026-12-01", (served, row)


def test_p3_an_empty_bundle_writes_one_row_as_a_recall_with_no_hits_does(ws: str) -> None:
    import asyncio

    from mind_mem.mcp.server import mcp
    from mind_mem.recall_digests import served_set_digest

    bundle = _call(ws, "memory://topic/nothing-is-tagged-so")
    assert bundle["blocks"] == [] and len(_rows(ws)) == 1
    row = _rows(ws)[-1]
    assert row.ids == () and row.served_digest == served_set_digest(())
    assert bundle["served"]["served_proof"] == "recorded" and bundle["served"]["served_seq"] == row.seq
    with workspace_env(ws):
        recall = json.loads(asyncio.run(mcp.call_tool("recall", {"query": "zzqx vvkw", "limit": 5})).content[0].text)
    assert recall["results"] == [] and recall["attestation"]["served_proof"] == "recorded"
    assert _rows(ws)[-1].ids == ()  # the recall's own row has the same shape


def test_p3_an_opted_out_ledger_makes_no_file_and_the_bundle_says_disabled(ws: str) -> None:
    from mind_mem.served_ledger import ledger_enabled, ledger_path

    config_path = Path(ws, "mind-mem.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_path.write_text(json.dumps({**config, "served_ledger": {"enabled": False}}), encoding="utf-8")
    assert not ledger_enabled(ws), "positive control: the opt-out is read"
    served = _call(ws)["served"]
    assert not os.path.exists(ledger_path(ws))
    assert served["ledger_error"] == "disabled" and served["served_proof"] == "unproven" and served["served_seq"] is None
    assert all(key in served for key in KEYS)


def test_p3_switch_off_never_touches_the_ledger_folder(ws: str) -> None:
    from mind_mem.served_ledger import ledger_path

    folder = os.path.dirname(ledger_path(ws))
    set_flag(ws, False)
    assert not os.path.exists(folder)
    assert _call(ws)["error"].startswith("agent ergonomics are off")
    assert not os.path.exists(folder)
    set_flag(ws, True)  # positive control: the same call with the switch on makes the folder
    _call(ws)
    assert os.path.isdir(folder)
    shutil.rmtree(folder)


# --- P4: a held ledger lock does not stall the served server -------------------------------

HOLDER = r"""
import os, sys, time
from mind_mem.mind_filelock import FileLock
os.makedirs(os.path.dirname(sys.argv[1]), exist_ok=True)
with FileLock(sys.argv[1], timeout=10):  # the ledger's own cross-process lock, as another writer takes it
    print("held", flush=True)
    time.sleep(float(sys.argv[2]))
"""

WAITER = r"""
import asyncio, json, os, subprocess, sys, time
from pathlib import Path
from _ergonomics_ws import make_workspace, workspace_env
from mind_mem.mcp.server import mcp
from mind_mem.served_ledger import ledger_path

ws = make_workspace(Path(sys.argv[1]))
lock = ledger_path(ws)  # FileLock adds the ".lock"
holder = subprocess.Popen([sys.executable, "-c", sys.argv[2], lock, "6"], stdout=subprocess.PIPE, text=True)
assert holder.stdout.readline().strip() == "held"

async def main():
    started = time.monotonic()
    call = asyncio.ensure_future(mcp.call_tool("build_context", {"uri": "memory://topic/billing"}))
    await asyncio.sleep(0.5)
    await mcp.list_tools()
    listed = time.monotonic() - started
    body = json.loads((await call).content[0].text)
    return listed, time.monotonic() - started, body

with workspace_env(ws):
    listed, total, body = asyncio.run(main())
holder.wait()
print(json.dumps({"listed_s": listed, "total_s": total, "blocks": len(body.get("blocks", [])), "served": body.get("served")}))
"""


def test_p4_a_held_served_ledger_lock_does_not_stall_tools_list(tmp_path: Path) -> None:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "MIND_MEM_SCOPE": "admin", "PYTHONPATH": os.pathsep.join([str(TESTS), str(ROOT / "src")])}
    proc = subprocess.run(
        [sys.executable, "-c", WAITER, str(tmp_path), HOLDER], env=env, capture_output=True, text=True, encoding="utf-8", timeout=180
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["listed_s"] < 3.0, out  # the call waits for the other process; tools/list does not
    assert out["total_s"] >= 5.0, out  # positive control: the call really waited on the held lock
    assert out["blocks"] > 0 and out["served"]["served_proof"] == "recorded", out

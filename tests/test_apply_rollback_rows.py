# Copyright 2026 STARGA, Inc.
"""A failed apply puts back only the rows it wrote; every other row stays byte-identical.

Up to 5.0.3 the Postgres restore ran ``DELETE FROM blocks`` and re-inserted
only the minimal snapshot, so any failed apply emptied the store, and two
applies at once on one schema lost every record. The Postgres legs read
``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import contextlib
import io
import json
import multiprocessing
import os
import uuid

import pytest
from _older_proposal import without_source_digest
from _write_workers import apply_worker

from mind_mem import apply_engine
from mind_mem.apply_engine import apply_proposal, stage_supersede_decision
from mind_mem.governance_gate import config_path_for, get_gate
from mind_mem.init_workspace import init
from mind_mem.spec_binding import SpecBindingManager
from mind_mem.storage import get_block_store

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")


def _decision(block_id: str, statement: str) -> dict:
    return {
        "_id": block_id,
        "Statement": statement,
        "Date": "2026-12-01",
        "Status": "active",
        "Type": "decision",
        "Scope": "global",
        "Rationale": "seed",
        "Supersedes": "none",
        "Tags": "seed",
        "Sources": ["seed"],
    }


def _propose_mode(path: str) -> None:
    config = config_path_for(path)
    with open(config, encoding="utf-8") as handle:
        data = json.load(handle)
    data["governance_mode"] = "propose"
    with open(config, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    SpecBindingManager(config).rebind(config)


def _seed(path: str, rows: list[tuple[str, str]]) -> None:
    store = get_block_store(path)
    for block_id, statement in rows:
        with get_gate(path).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            store.write_block(_decision(block_id, statement))


@pytest.fixture
def folders(request, tmp_path, monkeypatch):
    """Two workspace folders on one Postgres schema, or one Markdown folder."""
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    schema = None
    if request.param == "postgres":
        if not _DSN:
            pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
        pytest.importorskip("psycopg")
        schema = f"rr_{uuid.uuid4().hex[:10]}"
    paths = []
    for name in ("a", "b") if schema else ("a",):
        path = str(tmp_path / name)
        os.makedirs(path)
        init(path, backend="postgres", dsn=_DSN, schema=schema) if schema else init(path)
        _propose_mode(path)
        paths.append(path)
    _seed(paths[0], [("D-20261201-001", "The alpha service uses plan 1."), ("D-20261201-002", "The bravo service uses plan 2.")])
    yield paths
    if schema:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _rows(path: str, *, rewritten: str = "") -> dict[str, str]:
    """Every stored record, as the exact bytes the store hands back.

    The *rewritten* row (the apply's target, put back by the rollback) keeps
    its content; only its update time moves, so that one field is left out.
    """
    store = get_block_store(path)
    rows = {str(b["_id"]): b for b in store.get_all(active_only=False)}
    if rewritten in rows:
        rows[rewritten] = {k: v for k, v in rows[rewritten].items() if k != "_updated_at"}
    return {bid: json.dumps(b, sort_keys=True, default=str) for bid, b in rows.items()}


def _stage(path: str, target: str, who: str) -> tuple[str, str]:
    proposal = stage_supersede_decision(
        path, target=target, statement=f"The {who} service now uses plan nine.", rationale=f"{who} rationale text", tags=["x"]
    )
    new_id = next(line for line in proposal["Ops"][0]["patch"].splitlines() if line.startswith("[")).strip("[]")
    return proposal["ProposalId"], new_id


def _apply(path: str, proposal_id: str) -> tuple[bool, str]:
    with contextlib.redirect_stdout(io.StringIO()):
        return apply_proposal(path, proposal_id)


def _corpus_bytes(path: str) -> dict[str, bytes]:
    out = {}
    for rel in ("decisions/DECISIONS.md", "intelligence/SIGNALS.md", "tasks/TASKS.md"):
        full = os.path.join(path, rel)
        if os.path.isfile(full):
            with open(full, "rb") as handle:
                out[rel] = handle.read()
    return out


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_failed_apply_leaves_every_unrelated_row_byte_identical(folders, monkeypatch) -> None:
    path = folders[0]
    _seed(path, [("D-20261130-001", "An unrelated decision of an earlier day.")])
    proposal_id, new_id = _stage(path, "D-20261201-001", "alpha")
    before_rows, before_bytes = _rows(path, rewritten="D-20261201-001"), _corpus_bytes(path)
    real_check, calls = apply_engine.check_preconditions, []

    def post_check_fails(ws):  # the op has written its rows; the post-check then withdraws the apply
        calls.append(ws)
        return real_check(ws) if len(calls) == 1 else (False, ["FAIL: planted post-check failure"])

    monkeypatch.setattr(apply_engine, "check_preconditions", post_check_fails)
    ok, message = _apply(path, proposal_id)
    assert not ok and "Post-checks failed" in message
    assert _rows(path, rewritten="D-20261201-001") == before_rows  # target active again, new id gone
    assert new_id not in _rows(path)
    if len(folders) == 1:
        assert _corpus_bytes(path) == before_bytes


@pytest.mark.parametrize("folders", ["postgres"], indirect=True)
def test_a_rollback_never_removes_a_row_another_writer_landed_during_the_apply(folders, monkeypatch) -> None:
    path, other = folders
    proposal_id, _new_id = _stage(path, "D-20261201-001", "alpha")
    real_check, calls = apply_engine.check_preconditions, []

    def other_writer_then_fail(ws):
        calls.append(ws)
        if len(calls) == 1:
            return real_check(ws)
        _seed(other, [("D-20261202-001", "Landed by the other folder while the apply ran.")])  # same file, same schema
        return False, ["FAIL: planted post-check failure"]

    monkeypatch.setattr(apply_engine, "check_preconditions", other_writer_then_fail)
    before = _rows(path, rewritten="D-20261201-001")
    assert not _apply(path, proposal_id)[0]
    after = _rows(path, rewritten="D-20261201-001")
    assert after.pop("D-20261202-001")
    assert after == before


@pytest.mark.parametrize("folders", ["postgres"], indirect=True)
def test_an_op_failure_rollback_keeps_every_row_it_did_not_write(folders) -> None:
    path = folders[0]
    proposal_id, _new_id = _stage(path, "D-20261201-001", "alpha")
    without_source_digest(path, proposal_id)  # older form: what is tested here comes after the check of the source
    import psycopg

    schema = get_block_store(path)._schema
    with psycopg.connect(_DSN, autocommit=True) as conn:  # the target vanishes, so the op fails and the rollback runs
        conn.execute(f"DELETE FROM {schema}.blocks WHERE id = 'D-20261201-001'")
    before = _rows(path)
    ok, message = _apply(path, proposal_id)
    assert not ok and "Op 0 failed" in message
    assert _rows(path) == before and "D-20261201-002" in before


@pytest.mark.parametrize("folders", ["postgres"], indirect=True)
def test_two_applies_at_once_on_one_schema_lose_no_row_and_one_succeeds(folders) -> None:
    first, second = folders
    staged = [_stage(first, "D-20261201-001", "alpha"), _stage(second, "D-20261201-002", "bravo")]
    assert staged[0][1] == staged[1][1]  # both folders staged the same decision id
    before = set(_rows(first))
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager:
        barrier = manager.Barrier(2)
        with ctx.Pool(2) as pool:
            results = pool.map(apply_worker, [(first, staged[0][0], barrier), (second, staged[1][0], barrier)])
    oks = [ok for _ws, ok, _msg in results]
    assert sorted(oks) == [False, True], results
    after = _rows(first)
    assert before <= set(after) and staged[0][1] in after
    loser = next(ws for ws, ok, _msg in results if not ok)
    assert "nothing was changed" in next(msg for _ws, ok, msg in results if not ok)
    applied = os.path.join(loser, "intelligence", "applied")
    assert not os.path.isdir(applied) or not os.listdir(applied)  # refused before any snapshot

# Copyright 2026 STARGA, Inc.
"""An applied decision never replaces a record that holds its id.

A decision id is picked when its proposal is staged. Another writer can land a
record under that id before the proposal is applied (a second session, or a
second workspace folder on the same database). The apply then refuses, names
the id, and leaves the other record and the retired decision untouched; it
never reports success for a record that is not there.

The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import uuid

import pytest

from mind_mem.admission import UngatedWriteError
from mind_mem.apply_create import create_new_blocks, taken_new_ids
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


@pytest.fixture
def folders(request, tmp_path, monkeypatch):
    """Two workspace folders: on one shared database (Postgres) or one folder twice (Markdown)."""
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    backend = request.param
    schema = None
    if backend == "postgres":
        if not _DSN:
            pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
        pytest.importorskip("psycopg")
        schema = f"t_{uuid.uuid4().hex[:10]}"
    paths = []
    for name in ("a", "b") if backend == "postgres" else ("a",):
        path = str(tmp_path / name)
        os.makedirs(path)
        init(path, backend="postgres", dsn=_DSN, schema=schema) if schema else init(path)
        _propose_mode(path)
        paths.append(path)
    store = get_block_store(paths[0])
    for number, who in ((1, "alpha"), (2, "bravo")):
        with get_gate(paths[0]).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            store.write_block(_decision(f"D-20261201-00{number}", f"The {who} service uses plan {number}."))
    yield paths
    if schema:
        import psycopg

        with psycopg.connect(_DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


_BACKENDS = pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)


def _apply(path: str, proposal_id: str) -> tuple[bool, str]:
    with contextlib.redirect_stdout(io.StringIO()):
        return apply_proposal(path, proposal_id)


def _stage(path: str, target: str, who: str) -> tuple[str, str]:
    proposal = stage_supersede_decision(
        path, target=target, statement=f"The {who} service now uses plan nine.", rationale=f"{who} rationale text", tags=["x"]
    )
    new_id = next(line for line in proposal["Ops"][0]["patch"].splitlines() if line.startswith("[")).strip("[]")
    return proposal["ProposalId"], new_id


@_BACKENDS
def test_an_apply_refuses_a_decision_id_that_another_record_took(folders) -> None:
    path = folders[0]
    proposal_id, new_id = _stage(path, "D-20261201-001", "alpha")
    store = get_block_store(path)
    with get_gate(path).admit_proposal(proposal_id="OTHER", content="[]", actor="other-writer"):
        store.write_block(_decision(new_id, "A different decision that took the id first."))
    before = sorted(b["_id"] for b in store.get_all(active_only=False))
    ok, message = _apply(path, proposal_id)
    assert not ok and new_id in message
    assert sorted(b["_id"] for b in get_block_store(path).get_all(active_only=False)) == before
    # Refused before a snapshot exists, so no restore ran: a restore on a shared store rewrites rows it does not own.
    assert not os.path.isdir(os.path.join(path, "intelligence", "applied")) or not os.listdir(os.path.join(path, "intelligence", "applied"))
    assert get_block_store(path).get_by_id(new_id)["Statement"] == "A different decision that took the id first."
    assert get_block_store(path).get_by_id("D-20261201-001")["Status"] == "active"  # not retired by a refused apply


@pytest.mark.parametrize("folders", ["postgres"], indirect=True)
def test_two_folders_staging_one_id_land_one_record_and_the_second_apply_says_it_failed(folders) -> None:
    other = folders[-1]
    first_id, new_id = _stage(folders[0], "D-20261201-001", "alpha")
    second_id, same_id = _stage(other, "D-20261201-002", "bravo")
    assert same_id == new_id  # staged separately, neither folder sees the other's proposal
    assert _apply(folders[0], first_id)[0]
    ok, message = _apply(other, second_id)
    assert not ok and new_id in message
    store = get_block_store(folders[0])
    assert store.get_by_id(new_id)["Statement"] == "The alpha service now uses plan nine."
    assert store.get_by_id("D-20261201-002")["Status"] == "active"
    assert sorted(b["_id"] for b in store.get_all(active_only=False)) == ["D-20261201-001", "D-20261201-002", new_id]


@_BACKENDS
def test_create_new_blocks_never_replaces_and_names_the_taken_id(folders) -> None:
    path = folders[0]
    store = get_block_store(path)
    block = _decision("D-20261201-001", "Replacement text for a taken id.")
    with get_gate(path).admit_proposal(proposal_id="P-1", content="[]", actor="test"):
        refusal = create_new_blocks(store, [block], "append_block")
    assert refusal and "D-20261201-001" in refusal
    assert store.get_by_id("D-20261201-001")["Statement"] == "The alpha service uses plan 1."
    op = {"op": "append_block", "patch": "[D-20261201-001]\nStatement: x\nStatus: active\n\n[D-20261209-001]\nStatement: y\nStatus: active"}
    assert taken_new_ids(store, {"Ops": [op]}) == ["D-20261201-001"]


@_BACKENDS
def test_create_new_blocks_still_needs_an_open_admission(folders) -> None:
    store = get_block_store(folders[0])
    with pytest.raises(UngatedWriteError):
        create_new_blocks(store, [_decision("D-20261209-001", "No scope is open.")], "append_block")


class _BlindProbe:
    """A store whose existence probe says every id is free, as when another writer takes it after the probe."""

    def __init__(self, store):
        self._store = store

    def get_by_id(self, block_id):
        return None

    def __getattr__(self, name):
        return getattr(self._store, name)


@_BACKENDS
def test_an_id_taken_after_the_probe_is_still_refused_and_never_replaced(folders) -> None:
    path = folders[0]
    store = get_block_store(path)
    block = _decision("D-20261201-001", "Replacement text for a taken id.")
    with get_gate(path).admit_proposal(proposal_id="P-1", content="[]", actor="test") as receipt:
        refusal = create_new_blocks(_BlindProbe(store), [block], "append_block")
        assert not receipt.landings  # the refused claim is not a landing
    assert refusal and "D-20261201-001" in refusal
    assert store.get_by_id("D-20261201-001")["Statement"] == "The alpha service uses plan 1."

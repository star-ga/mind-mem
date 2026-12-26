# Copyright 2026 STARGA, Inc.
"""A delete door whose store does not start, and the reads of one delete on an encrypted store."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CANARY, DER, DOORS, SRC, TSK, blk, derived, internal, logged, make, planted, refuse_write, write
from test_erase_on_an_encrypted_store import ROOT, _derivations, _status
from test_erase_on_an_encrypted_store import ws as sealed_ws  # noqa: F401

from mind_mem import block_cas, governance_gate, storage
from mind_mem.block_store import CorpusEncodingError
from mind_mem.derivation_closure import ERASE, ErasePlan
from mind_mem.mcp.tools import memory_ops
from mind_mem.storage import get_block_store
from mind_mem.storage.refusal import StoreRefused, refusal_body

KEY = "erase_incomplete"
BOTH = pytest.mark.parametrize("door", sorted(DOORS))


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def _no_store(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def fails(*_args: Any, **_kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(memory_ops, "get_block_store", fails)
    monkeypatch.setattr(storage, "get_block_store", fails)


def _reply(door: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """*body* as the door sends it with an error."""
    return (500, {**body, "id": SRC}) if door == "rest" else (0, {"_schema_version": "1.0", **body, "block_id": SRC})


@BOTH
def test_a_store_that_does_not_start_is_an_error_with_no_text_of_it(
    ws: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    _no_store(monkeypatch, planted(ws))
    with caplog.at_level(logging.ERROR):
        assert DOORS[door](ws) == _reply(door, {**internal(door), "verified": False})
    event = {"rest": "delete_memory_store_init_failed", "mcp": "mcp_delete_memory_item_failed"}[door]
    (record,) = [item.__dict__ for item in caplog.records if item.getMessage() == event]
    if door == "rest":
        assert (record["error"], record["block_id"], record["cause"]) == (logged(planted(ws), ws), SRC, "")
        trace = logging.Formatter().format(caplog.records[-1])  # the stdlib formatter drops the fields: the trace holds the cause
        assert logged(planted(ws), ws) in trace and CANARY not in trace and ws not in trace
    else:
        assert record["data"] == {"block_id": SRC, "where": "markdown corpus", "error": logged(planted(ws), ws), "cause": ""}


@BOTH
def test_a_file_that_stops_the_start_is_named_from_the_workspace(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    _no_store(monkeypatch, CorpusEncodingError(str(Path(ws, "decisions", "LEGACY.md")), "byte 0x97"))
    named = {"error": "corpus file is not valid UTF-8", "code": "corpus_encoding", "detail": "byte 0x97", "file": "decisions/LEGACY.md"}
    assert DOORS[door](ws) == _reply(door, {**named, "verified": False})


@BOTH
def test_a_refused_start_is_answered_with_its_cause(ws: str, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    refused = StoreRefused(f"no store at {ws}", cause="salt_damaged", workspace=ws)
    _no_store(monkeypatch, refused)
    code, body = DOORS[door](ws)
    assert code in (0, 500) and {key: body[key] for key in refusal_body(refused)} == refusal_body(refused), body
    assert ws not in json.dumps(body)


def test_a_refusal_inside_the_delete_is_a_server_error(sealed_ws: str) -> None:  # noqa: F811
    path = Path(sealed_ws, ROOT)
    path.write_bytes(path.read_bytes()[:-1] + bytes([path.read_bytes()[-1] ^ 1]))
    assert DOORS["rest"](sealed_ws)[0] == 500


def test_a_partial_erase_and_an_unfinished_one_derive_no_other_key(sealed_ws: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    calls = _derivations(monkeypatch)
    refuse_write(monkeypatch, sealed_ws, TSK)
    assert DOORS["rest"](sealed_ws)[1][KEY]["still_live"] == [TSK] and len(calls) == 1
    monkeypatch.setattr(governance_gate, "get_gate", lambda _ws: (_ for _ in ()).throw(RuntimeError("no gate")))
    assert DOORS["rest"](sealed_ws)[1][KEY]["tombstoned"] == [DER] and len(calls) == 2, "one key for each call"


def test_a_file_made_after_the_read_of_the_door_is_in_the_plan(sealed_ws: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    tasks, real = Path(sealed_ws, "tasks", "TASKS.md"), block_cas.door_read
    tasks.unlink()
    get_block_store(sealed_ws)._em.accept_files()  # the owner removed a sealed file by hand and says so

    def read_then_made(store: Any, block_id: str) -> Any:
        seen = real(store, block_id)
        write(sealed_ws, "tasks/TASKS.md", derived(TSK) + blk("T-20260101-009"))
        return seen

    monkeypatch.setattr(block_cas, "door_read", read_then_made)
    assert DOORS["rest"](sealed_ws)[0] == 200
    assert _status(sealed_ws, TSK) == "tombstoned" and _status(sealed_ws, "T-20260101-009") == "active"


def test_a_plan_compares_and_shows_no_store() -> None:
    plan, other = ErasePlan(frozenset({SRC}), ERASE), ErasePlan(frozenset({SRC}), ERASE, store=object())
    assert plan.store is None and plan == other and repr(plan) == repr(other)

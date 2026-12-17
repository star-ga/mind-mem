# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "folders" fixture as its argument)
"""Strict door mode: every served door writes create-only or compare-and-set, on both stores (5.0.4 write rule W5).

With ``MIND_MEM_STRICT_DOORS=1`` (:func:`mind_mem.block_cas.strict_doors`)
both stores raise :class:`~mind_mem.block_cas.UnconditionalWriteError` on a
write or delete that carries no expectation. Each door below runs once in
that mode and must not raise: a create, an apply (supersede: field update,
list append, new block), its operator rollback, a failed apply and its
undo, re-extract, the HTTP delete and clear routes, the MCP delete tool, an
agent message, and the ``mm wal-replay`` and ``mm apply-undo`` verbs.
The control: a raw ``write_block`` and a raw ``delete_block`` are refused.
The Postgres legs read ``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import contextlib
import io
import json
import os

import pytest
from test_apply_rollback_rows import _apply, _stage, folders  # noqa: F401  (a fixture)
from test_failed_apply_keeps_later_writes import _post_check_fails_after

from mind_mem import apply_engine, mm_cli
from mind_mem.block_cas import STRICT_ENV, UnconditionalWriteError, strict_doors
from mind_mem.block_create import BlockStoreError, create_block
from mind_mem.governance_gate import get_gate
from mind_mem.storage import get_block_store

TARGET = "D-20261201-001"
FRESH = {"_id": "D-20261205-301", "Statement": "made by a strict-mode create", "Status": "active", "Date": "2026-12-05"}


def _strict(exc: BaseException) -> bool:
    """The refusal is the strict-mode one (Postgres wraps it in a ``BlockStoreError``)."""
    return isinstance(exc, UnconditionalWriteError) or isinstance(exc.__cause__, UnconditionalWriteError)


def _get(path: str, block_id: str) -> dict | None:
    return get_block_store(path).get_by_id(block_id)


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_raw_write_and_a_raw_delete_are_refused_in_strict_mode(folders) -> None:
    path = folders[0]
    store = get_block_store(path)
    with strict_doors():
        assert os.environ[STRICT_ENV] == "1"
        with get_gate(path).admit_proposal(proposal_id="RAW", content="[]", actor="raw"), pytest.raises(BlockStoreError) as raw:
            store.write_block({**_get(path, TARGET), "Rationale": "a raw write"})
        assert _strict(raw.value)
        with get_gate(path).admit_delete(TARGET, rationale="raw", actor="raw"), pytest.raises(BlockStoreError) as raw:
            store.delete_block(TARGET)
        assert _strict(raw.value)
    assert STRICT_ENV not in os.environ and _get(path, TARGET).get("Rationale") != "a raw write"


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_the_apply_doors_run_in_strict_mode(folders, monkeypatch) -> None:
    path = folders[0]
    monkeypatch.setenv(STRICT_ENV, "1")
    proposal_id, new_id = _stage(path, TARGET, "beta")
    real = apply_engine.check_preconditions
    _post_check_fails_after(monkeypatch, lambda: None)
    ok, message = _apply(path, proposal_id)
    assert not ok and "Post-checks failed" in message, message
    assert _get(path, new_id) is None and _get(path, TARGET)["Status"] == "active"
    monkeypatch.setattr(apply_engine, "check_preconditions", real)
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    ok, message = _apply(path, proposal_id)
    assert ok, message
    ts = os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].strip()))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert apply_engine.rollback(path, ts, reason="strict mode"), out.getvalue()
    assert _get(path, new_id) is None and _get(path, TARGET)["Status"] == "active"
    for argv in (["wal-replay", path], ["wal-status", path]):
        with contextlib.redirect_stdout(io.StringIO()):
            assert mm_cli.main(argv) == 0, argv


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_the_record_doors_run_in_strict_mode(folders, monkeypatch) -> None:
    from mind_mem import pipeline_hash
    from mind_mem.agent_messaging import send_message
    from mind_mem.http_transport import _handle_clear, _handle_delete_memory
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    path = folders[0]
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv(STRICT_ENV, "1")
    with get_gate(path).admit_proposal(proposal_id="NEW", content="[]", actor="creator"):
        create_block(get_block_store(path), dict(FRESH))
    monkeypatch.setattr(pipeline_hash, "pipeline_dirty_blocks", lambda _ws: [TARGET])
    result = pipeline_hash.reextract_dirty_blocks(path)
    assert result["ids"] == [TARGET] and not result.get("refused"), result
    assert send_message(path, "strict mode message", to="peer", sender="strict", reindex=False)
    with use_workspace(path):
        payload = json.loads(delete_memory_item(FRESH["_id"], "strict mode"))
    assert payload.get("status") == "deleted", payload
    status, body = _handle_delete_memory(path, TARGET, actor="alice")
    assert status == 200 and _get(path, TARGET) is None, body
    status, body = _handle_clear(path, {"confirm": "yes-i-really-want-to-clear", "rationale": "strict door mode clear"}, actor="alice")
    assert status == 200 and not body.get("refused"), body

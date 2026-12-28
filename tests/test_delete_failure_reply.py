# Copyright 2026 STARGA, Inc.
"""A delete that raises answers with a fixed refusal key and message, never the exception text.

``delete_memory_item`` used to return ``"Delete failed: {exc}"`` (the Markdown
leg) and ``"Delete failed on the <backend> block store: {exc}"`` (the store
leg). An exception's text can name a server path or a stored value, and the
reply goes to the caller. Both legs now answer ``{"error": "delete_failed",
"message": <fixed text>}``; the local log holds the cause, so that an operator
can act on it, with each secret-shaped value replaced. Each test raises an
exception whose text holds a path and such a value: the reply holds neither.

A refusal of the governance gate has its own fixed key and message: the gate's
text names the workspace, so it goes to the local log only. An error at
admission that is no refusal gives the ``delete_failed`` reply. Both are shown
on a workspace that ``init`` made, with no fault injected into the code.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

import pytest
from test_governed_delete_mcp_tool import SEED_ID, _call, _GovernedStore, _make_ws, _present, _seed

from mind_mem import init_workspace
from mind_mem.governance_gate import evict_gate
from mind_mem.mcp.tools import memory_ops

SERVER_PATH = "/srv/" + "private-tenant" + "/decisions/DECISIONS.md"
SECRET = "ghp_" + "deletefailure" + "0" * 23
FAILURE_TEXT = f"cannot open {SERVER_PATH} with token {SECRET}"


class _Records(logging.Handler):
    """Every record the MCP logger emits, with its structured data."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.rows: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.rows.append(record.getMessage() + " " + json.dumps(getattr(record, "data", None), default=str))


@pytest.fixture()
def records(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Records]:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    handler = _Records()
    logger = logging.getLogger("mind-mem.mcp_server")
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)


def _raise(*_args, **_kwargs):
    raise RuntimeError(FAILURE_TEXT)


def _assert_fixed_refusal(reply: dict, records: _Records, where: str) -> None:
    assert reply["error"] == "delete_failed" == memory_ops.DELETE_FAILED, reply
    assert reply["block_id"] == SEED_ID and reply.get("status") != "deleted"
    assert where in reply["message"]
    text = json.dumps(reply)
    assert SERVER_PATH not in text and SECRET not in text and "private-tenant" not in text
    logged = " ".join(records.rows)
    assert "mcp_delete_memory_item_failed" in logged and "RuntimeError: cannot open" in logged, logged
    assert SECRET not in logged and "[REDACTED:github_token]" in logged, logged


def test_the_markdown_leg_answers_with_the_fixed_refusal(tmp_path: Path, records: _Records, monkeypatch) -> None:
    ws = _make_ws(tmp_path, "mdws", {"block_store": {"backend": "markdown"}})
    try:
        _seed(ws, SEED_ID, "the block the failed delete must leave")
        assert _present(ws, SEED_ID)
        monkeypatch.setattr(memory_ops, "get_block_store", _raise)
        _assert_fixed_refusal(_call(ws, SEED_ID), records, "markdown")
        monkeypatch.undo()
        assert _present(ws, SEED_ID), "a failed delete removed the block"
    finally:
        evict_gate(ws)


def test_the_store_leg_answers_with_the_fixed_refusal(tmp_path: Path, records: _Records, monkeypatch) -> None:
    ws = _make_ws(tmp_path, "pgws", {"block_store": {"backend": "postgres", "dsn": "postgresql:///unused"}})
    store = _GovernedStore({SEED_ID: "the store-resident block"})
    monkeypatch.setattr("mind_mem.storage.get_block_store", lambda workspace, config=None: store)
    monkeypatch.setattr(memory_ops, "get_block_store", lambda workspace, config=None: store)
    monkeypatch.setattr(store, "delete_block", _raise)
    try:
        _assert_fixed_refusal(_call(ws, SEED_ID), records, "postgres block store")
        assert store.get_by_id(SEED_ID) is not None, "a failed delete removed the block"
    finally:
        evict_gate(ws)


def test_a_store_record_changed_after_its_read_still_names_the_cause(tmp_path: Path, records: _Records, monkeypatch) -> None:
    """The compare-and-set refusal is not an error: it keeps its own message and no ``delete_failed`` key."""
    from mind_mem import block_cas

    ws = _make_ws(tmp_path, "pgws", {"block_store": {"backend": "postgres", "dsn": "postgresql:///unused"}})
    store = _GovernedStore({SEED_ID: "the store-resident block"})
    monkeypatch.setattr("mind_mem.storage.get_block_store", lambda workspace, config=None: store)
    monkeypatch.setattr(memory_ops, "get_block_store", lambda workspace, config=None: store)
    monkeypatch.setattr(block_cas, "delete_unchanged", lambda _store, seen: block_cas.DeleteResult((), tuple(seen), ()))
    try:
        reply = _call(ws, SEED_ID)
        assert reply["error"] != memory_ops.DELETE_FAILED and "changed after it was read" in reply["error"], reply
        assert store.get_by_id(SEED_ID) is not None
    finally:
        evict_gate(ws)


def test_a_missing_corpus_file_is_named_without_the_server_path(tmp_path: Path, records: _Records) -> None:
    ws = _make_ws(tmp_path, "mdws", {"block_store": {"backend": "markdown"}})
    try:
        reply = _call(ws, "T-20260901-001")
        assert reply["error"] == "Source file not found: tasks/TASKS.md", reply
        assert str(tmp_path) not in json.dumps(reply)
    finally:
        evict_gate(ws)


@pytest.fixture()
def armed_ws(tmp_path: Path) -> Iterator[str]:
    """A workspace that ``init`` made, so its config is bound, with one block of record."""
    ws = str(tmp_path / "private-tenant" / "ws")
    init_workspace.init(ws)
    _seed(ws, SEED_ID, "the block the refused delete must leave")
    try:
        yield ws
    finally:
        evict_gate(ws)


def test_a_governance_refusal_shows_no_server_path(armed_ws: str, records: _Records) -> None:
    binding = Path(armed_ws, ".spec_binding.json")
    kept = binding.read_bytes()
    binding.unlink()
    reply = _call(armed_ws, SEED_ID, rationale="probe rationale")
    assert reply["error"] == "governance_refused" and reply["block_id"] == SEED_ID, reply
    assert "mm bind" in reply["message"], "the reply does not tell the operator what to do"
    text = json.dumps(reply)
    assert armed_ws not in text and "private-tenant" not in text and ".spec_binding.json" not in text, reply
    assert _present(armed_ws, SEED_ID), "a refused delete removed the block"
    logged = " ".join(records.rows)
    assert "mcp_delete_memory_item_refused" in logged and "GovernanceBypassError: " in logged, "the local log lost the cause"
    assert "private-tenant" not in logged, "the local log names a folder of the server"

    binding.write_bytes(kept)
    evict_gate(armed_ws)
    assert _call(armed_ws, SEED_ID, rationale="probe rationale")["status"] == "deleted", "the control delete failed"
    assert not _present(armed_ws, SEED_ID)


def test_an_admission_error_that_is_no_refusal_answers_with_the_fixed_reply(armed_ws: str, records: _Records) -> None:
    """A binding file that does not parse raises an error that names its path; it is no ``GovernanceBypassError``."""
    Path(armed_ws, ".spec_binding.json").write_text("{not json", encoding="utf-8")
    reply = _call(armed_ws, SEED_ID, rationale="probe rationale")
    assert reply["error"] == memory_ops.DELETE_FAILED and reply["block_id"] == SEED_ID, reply
    text = json.dumps(reply)
    assert armed_ws not in text and "private-tenant" not in text, reply
    assert _present(armed_ws, SEED_ID), "a failed delete removed the block"
    assert "SpecBindingCorruptedError: " in " ".join(records.rows)

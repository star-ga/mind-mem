# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""The MCP ``rollback_proposal`` takes the refusal key of the reason screen from a returned value.

``apply_engine.rollback_outcome`` returns ``(rolled back, refusal key)``; the
key is one of the reply keys of ``propose_update`` when the reason screen
refused, else ``None``. The reply never depends on the words the engine prints:
with every ``print`` of the engine silenced the reply still names the key.
"""

from __future__ import annotations

import contextlib
import io
import json

import pytest
from _reason_screen_fixtures import CLEAN, REASON, applied, set_policy
from test_undo_operator_steps import _status, ws  # noqa: F401  (ws is a fixture)

from mind_mem import apply_engine
from mind_mem.approval_identity import approving_as, local_operator

MARKDOWN = pytest.mark.parametrize("ws", ["markdown"], indirect=True)


def _outcome(ws_path: str, snap: str, reason: str) -> tuple[bool, str | None]:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return apply_engine.rollback_outcome(ws_path, snap, reason=reason)


@MARKDOWN
@pytest.mark.parametrize(("mode", "key"), [("reject", "redaction_refused"), ("sideways", "compliance_config_invalid")])
def test_the_reply_key_survives_a_change_of_the_printed_words(ws, mode, key, monkeypatch) -> None:
    from mind_mem.mcp.tools import governance

    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, mode)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setattr(apply_engine, "print", lambda *_a, **_k: None, raising=False)
    with approving_as(local_operator()):  # the caller is the one that approved
        reply = json.loads(governance.rollback_proposal(snap, reason=REASON))
    assert reply["success"] is False
    assert reply.get("error") == key, reply
    assert _status(ws, pid) == "applied"


@MARKDOWN
def test_rollback_outcome_returns_the_key_and_rollback_stays_a_bool(ws, monkeypatch) -> None:
    pid, snap = applied(ws, monkeypatch)
    set_policy(ws, "reject")
    assert _outcome(ws, snap, REASON) == (False, "redaction_refused")
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply_engine.rollback(ws, snap, reason=REASON) is False
    assert _outcome(ws, "20990101-000000", CLEAN) == (False, None), "a refusal of another cause carries no screen key"
    assert _outcome(ws, snap, CLEAN) == (True, None)
    assert _status(ws, pid) == "rolled_back"
    assert _outcome(ws, snap, CLEAN) == (False, None), "a second rollback is refused by its read-only checks"


@MARKDOWN
def test_a_held_apply_lock_refuses_with_no_key(ws, monkeypatch) -> None:
    _pid, snap = applied(ws, monkeypatch)

    def _held(*_args, **_kwargs):
        raise OSError("the apply lock is held")

    monkeypatch.setattr("mind_mem.mind_filelock.FileLock", _held)
    assert _outcome(ws, snap, CLEAN) == (False, None)
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply_engine.rollback(ws, snap, reason=CLEAN) is False


@MARKDOWN
def test_a_close_that_fails_and_an_escaping_snapshot_path_refuse_with_no_key(ws, monkeypatch) -> None:
    _pid, snap = applied(ws, monkeypatch)
    monkeypatch.setattr(apply_engine, "finish_rollback", lambda *_a, **_k: False)
    assert _outcome(ws, snap, CLEAN) == (False, None), "a rollback whose close failed reads as rolled back"
    monkeypatch.undo()

    def _escapes(*_args, **_kwargs):
        raise ValueError("the snapshot path escapes the workspace")

    monkeypatch.setattr(apply_engine, "_safe_resolve", _escapes)
    assert _outcome(ws, snap, CLEAN) == (False, None), "a snapshot path that escapes reads as rolled back"

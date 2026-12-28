# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""A multi-line reason whose lines the reader takes as structure is escaped, so the status write takes it.

A continuation line that starts with ``-`` (a PEM armour line, a list item)
is not a continuation to the block reader: it became an unparsed line, the
status rewrite refused it, and the rollback returned ``False`` after its
restore. The sanitizer now escapes it with the reader's own rule, under
``off`` and ``flag``, through the rollback and the rejection doors.
"""

from __future__ import annotations

import json

import pytest
from _reason_screen_fixtures import PROPOSED, applied, rollback, set_policy, stage, text
from test_undo_operator_steps import _receipt, _status, ws  # noqa: F401  (ws is a fixture)

from mind_mem import undo_journal
from mind_mem.block_parser import parse_blocks
from mind_mem.proposal_status import _sanitize_reason_for_markdown

PEM = "\n".join(["-----BEGIN " + "RSA PRIVATE KEY-----", "MIIB" + "reasonscreen" * 4, "-----END " + "RSA PRIVATE KEY-----"])
MULTI = f"reverting: the operator pasted a key\n{PEM}\n- and a list item\nby mistake"
MARKDOWN = pytest.mark.parametrize("ws", ["markdown"], indirect=True)
MODES = pytest.mark.parametrize("mode", ["off", "flag"])


def _block(ws_path: str, pid: str) -> dict:
    (block,) = [b for b in parse_blocks(text(ws_path, PROPOSED)) if b.get("ProposalId") == pid]
    return block


def _reads_back(ws_path: str, pid: str, status: str, keys_before: set[str]) -> None:
    block = _block(ws_path, pid)
    assert block["Status"] == status
    assert not block.get("_unparsed"), block.get("_unparsed")
    new_keys = {k for k in block if not k.startswith("_")} - keys_before
    assert new_keys <= {"Reason", "Rejected", "RolledBack"}, new_keys
    assert "BEGIN RSA PRIVATE KEY" in block["Reason"] and "and a list item" in block["Reason"]


@MARKDOWN
@MODES
def test_a_multi_line_reason_rolls_back_and_reads_back_as_one_block(ws, mode, monkeypatch) -> None:
    pid, snap = applied(ws, monkeypatch)
    if mode == "flag":
        set_policy(ws, "flag", every_detector=True)
    keys_before = {k for k in _block(ws, pid) if not k.startswith("_")}
    ok, out = rollback(ws, snap, MULTI)
    assert ok, out[-1500:]
    _reads_back(ws, pid, "rolled_back", keys_before)
    assert "Result: rolled_back" in _receipt(ws, snap)
    assert undo_journal.pending(ws) == [], "the rollback journal stayed pending"


@MARKDOWN
@MODES
def test_a_multi_line_reason_rejects_and_reads_back_as_one_block(ws, mode, monkeypatch) -> None:
    from mind_mem.mcp.tools import governance

    pid = stage(ws)
    if mode == "flag":
        set_policy(ws, "flag", every_detector=True)
    keys_before = {k for k in _block(ws, pid) if not k.startswith("_")}
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    reply = json.loads(governance.reject_proposal(pid, MULTI))
    assert reply.get("status") == "rejected", reply
    _reads_back(ws, pid, "rejected", keys_before)


def test_the_escape_touches_only_continuation_lines_the_reader_would_not_continue() -> None:
    assert _sanitize_reason_for_markdown("- a first line stays") == "- a first line stays"
    assert _sanitize_reason_for_markdown("one line\n  - item\nplain") == "one line\n\\- item\nplain"
    assert _sanitize_reason_for_markdown("a\nb-c") == "a\nb-c"
    assert _sanitize_reason_for_markdown("a\n\nb") == "a\n\nb", "a blank later line is left as it is"


def test_the_reader_rule_is_one_rule() -> None:
    from mind_mem.block_parser import continues_field

    assert continues_field("  more text") and continues_field("    # indented")
    assert not continues_field(" one space") and not continues_field("  - item") and not continues_field("    -----BEGIN")
    (block,) = parse_blocks("[D-20261220-001]\nStatement: first\n  second\n one space\n")
    assert block["Statement"] == "first\nsecond" and block["_unparsed"] == [" one space"]

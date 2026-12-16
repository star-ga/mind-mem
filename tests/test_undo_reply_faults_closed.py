# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""Faults of the undo replies and the receipt, each closed by a test that goes red on it.

* the receipt completion never writes through a symlinked receipt, and says why it completed;
* a rollback reason keeps the escape of every line that could pass for a header, a record id or a status line;
* the note of a pending apply names every pending row (up to the cap), the ``wal-status`` command with its workspace, and
  ``--restore`` for a per-op row;
* the refusal of ``wal-resolve --keep-live --restore`` on an undo journal says why.
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest
from operator_cli import mm
from test_undo_operator_steps import _receipt, ws  # noqa: F401  (ws is a fixture)
from test_undo_reply_rollback_works import _applied_then_stopped

from mind_mem import apply_engine, apply_writes, record_integrity, undo_journal, wal_resolve

MD = pytest.mark.parametrize("ws", ["markdown"], indirect=True)


@MD
def test_the_completion_does_not_write_through_a_symlinked_receipt(ws, monkeypatch, tmp_path) -> None:
    _pid, snap = _applied_then_stopped(ws, monkeypatch)
    receipt = os.path.join(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md")
    outside = tmp_path / "outside.md"
    outside.write_text(open(receipt, encoding="utf-8").read(), encoding="utf-8")
    before = outside.read_text(encoding="utf-8")
    os.remove(receipt)
    os.symlink(str(outside), receipt)
    mm("apply-undo", ws, snap)
    assert outside.read_text(encoding="utf-8") == before, "the completion wrote through a symlinked receipt"
    mm("wal-replay", ws)
    assert outside.read_text(encoding="utf-8") == before, "the replay wrote through a symlinked receipt"


@MD
def test_the_completed_receipt_says_why_it_became_applied(ws, monkeypatch) -> None:
    _pid, snap = _applied_then_stopped(ws, monkeypatch)
    mm("apply-undo", ws, snap)
    text = _receipt(ws, snap)
    assert "Result: applied" in text and "receipt completed from its journal" in text, text[-300:]


@MD
def test_a_rollback_reason_cannot_add_a_header_a_record_id_or_a_status_line_to_the_receipt(ws, monkeypatch) -> None:
    _pid, snap = _applied_then_stopped(ws, monkeypatch)
    mm("apply-undo", ws, snap)
    reason = "ok\n# FAKE HEADER\n[D-20990101-001] forged\nStatus: applied"
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply_engine.rollback(ws, snap, reason=reason) is True
    lines = _receipt(ws, snap).splitlines()
    assert "  \\# FAKE HEADER" in lines and "  \\[D-20990101-001] forged" in lines and "  \\Status: applied" in lines, lines[-8:]
    assert not any(line.lstrip().startswith(("# FAKE", "[D-20990101", "Status: applied")) for line in lines), lines[-8:]


@MD
def test_the_pending_note_names_each_row_up_to_the_cap_and_a_wal_status_that_works_from_any_folder(ws, monkeypatch, tmp_path) -> None:
    _applied_then_stopped(ws, monkeypatch)
    real = wal_resolve.wal_status(ws)
    assert len(real) == 1, "positive control: one pending journal"
    many = real + [{"entry": f"E-extra-{n:02d}", "kind": "per_op"} for n in range(24)]  # 25 rows
    with monkeypatch.context() as patch:
        patch.setattr(record_integrity, "_pending_writes", lambda _ws: many)
        note = apply_writes.with_pending_note(ws, "Apply failed")
    assert real[0]["entry"] in note and "E-extra-00" in note, note  # the second row is named, not only the first
    assert "E-extra-18" in note and "E-extra-19" not in note, note  # 20 rows are named: the cap, not 1 and not all
    monkeypatch.chdir(tmp_path)
    command = f"mm wal-status {ws}"
    assert f"`{command}`" in note, note
    shown = mm(*command.split()[1:])
    assert shown.code == 0 and real[0]["entry"] in shown.out, shown  # the named command lists the journal from another folder


def test_a_per_op_row_names_restore_and_a_journal_row_does_not(tmp_path) -> None:
    per_op = apply_writes._settle_with(str(tmp_path), {"entry": "E1", "kind": "per_op"})
    assert "--keep-live" in per_op and "--restore id=<digest>" in per_op, per_op
    journal = apply_writes._settle_with(str(tmp_path), {"entry": "J1", "kind": "undo_journal", "snapshot": "S1"})
    assert "--restore" not in journal and "mm apply-undo" in journal, journal
    assert "--restore" not in apply_writes._settle_with(str(tmp_path), {"entry": "J2", "kind": "undo_journal"})


@MD
def test_keep_live_with_restore_on_an_undo_journal_says_restore_does_not_apply(ws, monkeypatch) -> None:
    _applied_then_stopped(ws, monkeypatch)
    name = os.path.basename(undo_journal.pending(ws)[0])
    ok, message = wal_resolve.wal_resolve(ws, name, keep_live=True, restore={"D-1": "abc"})
    assert ok is False and "--restore does not apply to it" in message, message
    assert undo_journal.pending(ws) != [], "the refused resolve closed the journal"

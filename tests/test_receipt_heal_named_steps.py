# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""Each reply and each ``mm wal-status`` row of the receipt heal names the file at fault and a step that works there.

* a sealed journal that cannot be parsed is named as the sealed journal, never as the receipt, with its path;
* a row for a file that cannot be read names the repair first, then ``mm wal-replay``, as the reply does;
* a folder of snapshots that cannot be listed is shown, never hidden, by both ``mm wal-replay`` and ``mm wal-status``;
* the heal reads only snapshot ids the rollback door accepts (``<ts>`` and ``<ts>-<n>``), and no linked snapshot folder.

Each test RUNS the step a reply or a row names, in the same state. Markdown only: the Postgres legs are not run here (no DSN).
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone

import pytest
from operator_cli import mm
from test_undo_operator_steps import _receipt, ws  # noqa: F401  (ws is a fixture)
from test_undo_reply_rollback_works import _rollback_works
from test_undo_sealed_receipt_heal import _sealed_gap, _write_fails

from mind_mem import apply_engine, undo_journal

MD = pytest.mark.parametrize("ws", ["markdown"], indirect=True)
SEAL_FAULTS = {
    "nested too deep": b"[" * 200000 + b"]" * 200000,  # RecursionError in the JSON parser
    "not JSON": b'{"version": 2, "records": [',
    "not UTF-8": b'{"version": 2, "status": "\xff\xfe"}',
}


def _snap_dir(ws: str, snap: str) -> str:
    return os.path.join(ws, "intelligence", "applied", snap)


def _receipt_rows(ws: str) -> list[dict[str, str]]:
    return [row for row in json.loads(mm("wal-status", ws).out) if row.get("kind") == "receipt"]


def _run_settle(ws: str, settle: str):
    """The command a row's ``settle`` names (the text after the repair step, if any): ``mm wal-replay <ws>``."""
    command = settle.split("`")[1] if "`" in settle else settle
    assert command == f"mm wal-replay {ws}", settle
    return mm(*command.split()[1:])


@MD
@pytest.mark.parametrize("fault", sorted(SEAL_FAULTS))
def test_a_seal_that_cannot_be_parsed_is_named_as_the_seal_and_the_named_step_completes_it(ws, monkeypatch, fault) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    seal = os.path.join(_snap_dir(ws, snap), undo_journal.SEALED)
    good = open(seal, "rb").read()
    with open(seal, "wb") as handle:
        handle.write(SEAL_FAULTS[fault])
    journal, why = undo_journal.load_sealed(_snap_dir(ws, snap))  # never raised
    assert journal is None and f"{undo_journal.SEALED} is unreadable" in why, why
    replay = mm("wal-replay", ws)
    assert replay.code == 1 and f"{snap}: its sealed journal {os.path.realpath(seal)} could not be read (" in replay.out, replay
    assert "its receipt" not in replay.out and f"`mm wal-replay {ws}` completes it" in replay.out, replay
    rows = _receipt_rows(ws)
    assert [(row["snapshot"], row["status"]) for row in rows] == [(snap, "unreadable")], rows
    assert os.path.realpath(seal) in rows[0]["why"] and "its receipt" not in rows[0]["why"], rows
    assert rows[0]["settle"] == f"once that file can be read and written, `mm wal-replay {ws}` completes it", rows
    undo = mm("apply-undo", ws, snap)
    assert undo.code == 1 and os.path.realpath(seal) in undo.out and f"`mm apply-undo {ws} {snap}` completes it" in undo.out, undo
    assert "Result: in_progress" in _receipt(ws, snap)
    with open(seal, "wb") as handle:  # the step both name: repair that file, then the command
        handle.write(good)
    again = _run_settle(ws, rows[0]["settle"])
    assert again.code == 0 and "settled 1" in again.out, again
    assert _receipt_rows(ws) == []
    _rollback_works(ws, pid, snap)


@MD
def test_the_row_of_a_receipt_that_is_not_utf8_names_the_repair_before_the_command(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    path = os.path.join(_snap_dir(ws, snap), "APPLY_RECEIPT.md")
    good = open(path, "rb").read()
    with open(path, "ab") as handle:
        handle.write(b"Note: \xff\xfe\n")
    rows = _receipt_rows(ws)
    assert [(row["snapshot"], row["status"]) for row in rows] == [(snap, "unreadable")], rows
    assert rows[0]["why"].startswith(f"its receipt {os.path.realpath(path)} could not be read (UnicodeDecodeError: "), rows
    assert rows[0]["settle"] == f"once that file can be read and written, `mm wal-replay {ws}` completes it", rows
    assert mm("wal-replay", ws).code == 1, "the bare command completes a file that cannot be read"
    with open(path, "wb") as handle:  # the repair the row names first
        handle.write(good)
    again = _run_settle(ws, rows[0]["settle"])
    assert again.code == 0 and "settled 1" in again.out, again
    _rollback_works(ws, pid, snap)


@MD
def test_the_row_of_a_receipt_the_heal_could_not_write_names_wal_replay_and_it_completes_it(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(apply_engine, "update_receipt", _write_fails)
        assert mm("wal-replay", ws).code == 1
    rows = _receipt_rows(ws)
    assert rows == [
        {"entry": snap, "kind": "receipt", "snapshot": snap, "status": "in_progress",
         "why": "its receipt reads in_progress under a committed journal", "settle": f"mm wal-replay {ws}"}
    ], rows  # fmt: skip
    again = _run_settle(ws, rows[0]["settle"])
    assert again.code == 0 and "settled 1" in again.out, again
    _rollback_works(ws, pid, snap)


@MD
def test_a_folder_of_snapshots_that_cannot_be_listed_is_shown_and_the_named_step_completes_it(ws, monkeypatch) -> None:
    if os.geteuid() == 0:
        pytest.skip("root lists any folder")
    pid, snap = _sealed_gap(ws, monkeypatch)
    applied = os.path.join(ws, "intelligence", "applied")
    os.chmod(applied, 0o300)
    try:
        replay = mm("wal-replay", ws)
        rows = _receipt_rows(ws)
    finally:
        os.chmod(applied, 0o700)
    assert replay.code == 1 and "the snapshot folder could not be listed (PermissionError: " in replay.out, replay
    assert f"once that folder can be listed, `mm wal-replay {ws}` completes it" in replay.out, replay
    assert [(row["entry"], row["status"]) for row in rows] == [("intelligence/applied", "unreadable")], rows
    assert os.path.realpath(applied) in rows[0]["why"], rows
    assert rows[0]["settle"] == f"once that folder can be listed, `mm wal-replay {ws}` completes it", rows
    again = _run_settle(ws, rows[0]["settle"])  # the folder can be listed again
    assert again.code == 0 and "settled 1" in again.out, again
    _rollback_works(ws, pid, snap)


@MD
def test_apply_undo_never_completes_a_receipt_through_a_path_after_a_snapshot_id(ws, monkeypatch) -> None:
    _pid, snap = _sealed_gap(ws, monkeypatch)
    elsewhere = os.path.join(ws, "intelligence", "elsewhere")
    shutil.copytree(_snap_dir(ws, snap), elsewhere)
    before = open(os.path.join(elsewhere, "APPLY_RECEIPT.md"), "rb").read()
    result = mm("apply-undo", ws, f"{snap}/../../elsewhere")
    assert result.code != 0, result
    assert open(os.path.join(elsewhere, "APPLY_RECEIPT.md"), "rb").read() == before, "a receipt outside intelligence/applied changed"
    assert "Result: in_progress" in _receipt(ws, snap), "the snapshot the path starts with was changed"


@MD
def test_a_snapshot_of_a_second_apply_in_the_same_second_is_shown_and_healed(ws, monkeypatch) -> None:
    fixed = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(apply_engine, "_utc_now", lambda: fixed)
    os.makedirs(_snap_dir(ws, "20261216-120000"))  # the first apply of that second holds the bare id
    pid, snap = _sealed_gap(ws, monkeypatch)
    assert snap == "20261216-120000-2", "positive control: the snapshot did not take the suffixed id"
    rows = _receipt_rows(ws)
    assert [(row["snapshot"], row["status"]) for row in rows] == [(snap, "in_progress")], rows
    again = _run_settle(ws, rows[0]["settle"])
    assert again.code == 0 and "settled 1" in again.out and f"receipt of {snap} completed" in again.out, again
    assert "Result: applied" in _receipt(ws, snap)
    _rollback_works(ws, pid, snap)


@MD
def test_a_linked_snapshot_folder_is_neither_shown_nor_healed(ws, monkeypatch) -> None:
    _pid, snap = _sealed_gap(ws, monkeypatch)
    moved = os.path.join(ws, "moved")
    shutil.move(_snap_dir(ws, snap), moved)
    os.symlink(moved, _snap_dir(ws, snap))
    assert _receipt_rows(ws) == [], "wal-status shows a row whose settle step says nothing is pending"
    replay = mm("wal-replay", ws)
    assert replay.code == 0 and "nothing is pending" in replay.out, replay
    assert "Result: in_progress" in open(os.path.join(moved, "APPLY_RECEIPT.md"), encoding="utf-8").read()


@MD
def test_a_heal_of_a_receipt_with_no_proposal_says_why_rollback_refuses(ws, monkeypatch) -> None:
    _pid, snap = _sealed_gap(ws, monkeypatch)
    path = os.path.join(_snap_dir(ws, snap), "APPLY_RECEIPT.md")
    text = open(path, encoding="utf-8").read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("".join(line for line in text.splitlines(keepends=True) if not line.startswith("Proposal:")))
    replay = mm("wal-replay", ws)
    assert replay.code == 0 and "settled 1" in replay.out, replay
    assert "(rollback refuses it: the receipt names no Proposal, or is not UTF-8 text)" in replay.out, replay
    assert "undo it with rollback" not in replay.out, replay


@MD
def test_a_linked_seal_is_never_read_and_never_named(ws, monkeypatch) -> None:
    _pid, snap = _sealed_gap(ws, monkeypatch)
    seal = os.path.join(_snap_dir(ws, snap), undo_journal.SEALED)
    shutil.move(seal, os.path.join(ws, "seal-copy.json"))
    os.symlink(os.path.join(ws, "seal-copy.json"), seal)
    assert _receipt_rows(ws) == [], "a linked seal was read or named"
    replay = mm("wal-replay", ws)
    assert replay.code == 0 and "nothing is pending" in replay.out, replay
    assert "Result: in_progress" in _receipt(ws, snap)

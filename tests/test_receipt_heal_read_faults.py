# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""The receipt heal reads every snapshot it sweeps: no receipt it cannot read stops ``mm wal-replay`` or an apply.

* a receipt with bytes that are not UTF-8 is named when its sealed journal says ``committed``, and never stops the replay;
* a receipt that is a FIFO is never opened, so no replay and no apply waits on it;
* each receipt the heal could not complete is shown by ``mm wal-status``, and the step the reply names completes it;
* ``mm apply-undo`` heals only a snapshot under ``intelligence/applied``.

Each test RUNS the step a reply names. Markdown only: the Postgres legs are not run here (no DSN).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import threading

import pytest
from operator_cli import mm
from test_undo_journal_crash_points import _stage
from test_undo_operator_steps import _receipt, ws  # noqa: F401  (ws is a fixture)
from test_undo_reply_rollback_works import _rollback_works
from test_undo_sealed_receipt_heal import _sealed_gap, _stage_second, _write_fails

from mind_mem import apply_engine, wal_resolve, write_ahead_log

MD = pytest.mark.parametrize("ws", ["markdown"], indirect=True)
BAD = b"Proposal: P-1\nResult: applied \xff\xfe\n"


def _receipt_path(ws: str, snap: str) -> str:
    return os.path.join(ws, "intelligence", "applied", snap, "APPLY_RECEIPT.md")


def _stray(ws: str, name: str = "20991231-235959") -> str:
    """A snapshot folder with no sealed journal (what a refused apply leaves); returns its receipt path."""
    folder = os.path.join(ws, "intelligence", "applied", name)
    os.makedirs(folder)
    return os.path.join(folder, "APPLY_RECEIPT.md")


def _apply(ws: str, pid: str) -> tuple[bool, str]:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return apply_engine.apply_proposal(ws, pid)


@MD
def test_a_receipt_that_is_not_utf8_in_a_snapshot_with_no_seal_stops_neither_replay_nor_apply(ws, monkeypatch) -> None:
    with open(_stray(ws), "wb") as handle:
        handle.write(BAD)
    replay = mm("wal-replay", ws)
    assert replay.code == 0 and "nothing is pending" in replay.out, replay
    pid = _stage(ws)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    ok, reply = _apply(ws, pid)
    assert ok is True and "Applied successfully" in reply, reply


@MD
def test_a_sealed_gap_whose_receipt_is_not_utf8_is_named_and_the_named_step_completes_it(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    path = _receipt_path(ws, snap)
    good = open(path, "rb").read()
    with open(path, "ab") as handle:
        handle.write(b"Note: \xff\xfe\n")
    replay = mm("wal-replay", ws)
    assert replay.code == 1 and "UnicodeDecodeError" in replay.out and snap in replay.out, replay
    assert f"`mm wal-replay {ws}`" in replay.out and "1 receipt(s)" in replay.out, replay
    rows = json.loads(mm("wal-status", ws).out)
    assert [row["snapshot"] for row in rows if row.get("kind") == "receipt"] == [snap], rows
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply_engine.rollback(ws, snap, reason="an unreadable receipt") is False  # refused, never raised
    ok, reply = _apply(ws, _stage_second(ws))
    assert ok is True and snap in reply and "UnicodeDecodeError" in reply, reply  # the next apply names it in its reply
    with open(path, "wb") as handle:  # the step the reply names: repair the file, then mm wal-replay
        handle.write(good)
    again = mm("wal-replay", ws)
    assert again.code == 0 and "settled 1" in again.out, again
    _rollback_works(ws, pid, snap)


def _unblock_after(path: str, seconds: float) -> tuple[threading.Event, list[bool]]:
    """From *seconds* on, open the FIFO *path* for writing again and again: each reader blocked on it goes on, and is recorded."""
    waited: list[bool] = []
    stop = threading.Event()

    def unblock() -> None:
        stop.wait(seconds)
        while not stop.wait(0.2):
            try:
                fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)  # ENXIO: no reader waits
            except OSError:
                continue
            waited.append(True)
            os.close(fd)

    threading.Thread(target=unblock, daemon=True).start()
    return stop, waited


@MD
@pytest.mark.parametrize("where", ["no seal", "sealed gap"])
def test_a_fifo_receipt_is_never_opened_by_replay_apply_undo_or_apply(ws, monkeypatch, where) -> None:
    if where == "no seal":
        fifo, snap = _stray(ws), "20991231-235959"
    else:
        _pid, snap = _sealed_gap(ws, monkeypatch)
        fifo = _receipt_path(ws, snap)
        os.remove(fifo)
    os.mkfifo(fifo)
    stop, waited = _unblock_after(fifo, 5.0)
    try:
        replay = mm("wal-replay", ws)
        undo = mm("apply-undo", ws, snap)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            write_ahead_log.replay_reported(ws)
        monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
        ok, reply = _apply(ws, _stage_second(ws) if where == "sealed gap" else _stage(ws))
    finally:
        stop.set()
    assert waited == [], "a reader waited on the FIFO receipt"
    assert replay.code == 0 and "nothing is pending" in replay.out, replay
    assert "no pending undo" in undo.out and "undo it with rollback" not in undo.out, undo
    assert ok is True, reply


@MD
def test_a_receipt_the_heal_cannot_write_is_shown_by_wal_status_and_the_named_step_completes_it(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(apply_engine, "update_receipt", _write_fails)
        replay = mm("wal-replay", ws)
    assert replay.code == 1 and "could not be completed" in replay.out and "see wal-status" in replay.out, replay
    assert f"`mm wal-replay {ws}`" in replay.out, replay
    rows = json.loads(mm("wal-status", ws).out)
    named = [row for row in rows if row.get("kind") == "receipt"]
    assert [row["snapshot"] for row in named] == [snap] and named[0]["status"] == "in_progress", rows
    again = mm("wal-replay", ws)  # the step the reply named, once the file can be written
    assert again.code == 0 and "settled 1" in again.out, again
    assert [row for row in json.loads(mm("wal-status", ws).out) if row.get("kind") == "receipt"] == []
    _rollback_works(ws, pid, snap)


@MD
def test_the_next_apply_names_in_its_reply_a_receipt_it_could_not_complete(ws, monkeypatch) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    real, gap = apply_engine.update_receipt, _receipt_path(ws, snap)

    def fails_on_gap(path, *args, **kwargs):
        if os.path.realpath(path) == os.path.realpath(gap):
            raise OSError("planted: the receipt write failed")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(apply_engine, "update_receipt", fails_on_gap)
    ok, reply = _apply(ws, _stage_second(ws))
    assert ok is True and snap in reply and "could not be completed" in reply and f"`mm wal-replay {ws}`" in reply, reply
    monkeypatch.setattr(apply_engine, "update_receipt", real)
    assert mm("wal-replay", ws).code == 0
    _rollback_works(ws, pid, snap)


@MD
def test_apply_undo_never_completes_a_receipt_outside_the_applied_folder(ws, monkeypatch) -> None:
    _pid, snap = _sealed_gap(ws, monkeypatch)
    elsewhere = os.path.join(ws, "elsewhere")
    shutil.copytree(os.path.join(ws, "intelligence", "applied", snap), elsewhere)
    before = open(os.path.join(elsewhere, "APPLY_RECEIPT.md"), "rb").read()
    result = mm("apply-undo", ws, "../../elsewhere")
    assert result.code != 0, result
    assert open(os.path.join(elsewhere, "APPLY_RECEIPT.md"), "rb").read() == before, "a receipt outside intelligence/applied changed"
    ok, message = wal_resolve.apply_undo(ws, os.path.join("..", "..", "elsewhere"))
    assert ok is False and open(os.path.join(elsewhere, "APPLY_RECEIPT.md"), "rb").read() == before, message


@MD
@pytest.mark.parametrize("records", [[{"where": "x"}], ["not a record"], [{"where": "a", "block_id": "b", "bogus": 1}]])
def test_a_sealed_journal_of_the_wrong_shape_stops_neither_replay_nor_apply_undo(ws, monkeypatch, records) -> None:
    from mind_mem import undo_journal

    _pid, snap = _sealed_gap(ws, monkeypatch)
    seal = os.path.join(ws, "intelligence", "applied", snap, undo_journal.SEALED)
    data = json.loads(open(seal, encoding="utf-8").read())
    with open(seal, "w", encoding="utf-8") as handle:
        json.dump({**data, "records": records}, handle)
    replay = mm("wal-replay", ws)  # an unreadable seal proves no commit: named as the seal, and the receipt is left as is
    assert replay.code == 1 and f"its sealed journal {os.path.realpath(seal)} could not be read" in replay.out, replay
    undo = mm("apply-undo", ws, snap)
    assert "no pending undo" in undo.out and os.path.realpath(seal) in undo.out and "Traceback" not in undo.out + undo.err, undo
    assert "Result: in_progress" in _receipt(ws, snap)


@MD
@pytest.mark.parametrize("where", ["near the top", "after the first read"])
def test_rollback_and_apply_undo_refuse_a_receipt_that_is_not_utf8_and_never_raise(ws, monkeypatch, where) -> None:
    pid, snap = _sealed_gap(ws, monkeypatch)
    path = _receipt_path(ws, snap)
    good = open(path, "rb").read()
    pad = b"" if where == "near the top" else b"Note: " + b"x" * 65536 + b"\n"  # the Proposal line decodes, a later chunk does not
    with open(path, "ab") as handle:
        handle.write(pad + b"Note: \xff\xfe\nResult: applied\n")
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply_engine.rollback(ws, snap, reason="an unreadable receipt") is False
    undo = mm("apply-undo", ws, snap)
    assert undo.code == 1 and "UnicodeDecodeError" in undo.out and f"`mm apply-undo {ws} {snap}`" in undo.out, undo
    with open(path, "wb") as handle:  # the step the reply names: repair the file, then mm apply-undo
        handle.write(good)
    again = mm("apply-undo", ws, snap)
    assert "completed from its sealed journal (undo it with rollback)" in again.out, again
    _rollback_works(ws, pid, snap)


@MD
def test_a_fault_in_one_snapshot_is_named_and_the_sweep_goes_on_to_the_next(ws, monkeypatch) -> None:
    from mind_mem import undo_journal

    pid, snap = _sealed_gap(ws, monkeypatch)
    _stray(ws)
    real = undo_journal.load_sealed

    def planted(snap_dir: str):
        if os.path.basename(snap_dir) == "20991231-235959":
            raise RuntimeError("planted: a fault no reader expects")
        return real(snap_dir)

    monkeypatch.setattr(undo_journal, "load_sealed", planted)
    replay = mm("wal-replay", ws)
    assert replay.code == 1 and "20991231-235959" in replay.out and "RuntimeError" in replay.out, replay
    assert f"receipt of {snap} completed from its sealed journal" in replay.out, replay  # the sweep went on
    rows = json.loads(mm("wal-status", ws).out)
    assert [(row["snapshot"], row["status"]) for row in rows if row.get("kind") == "receipt"] == [("20991231-235959", "unreadable")]
    monkeypatch.setattr(undo_journal, "load_sealed", real)
    assert mm("wal-replay", ws).code == 0  # the named step, once the fault is gone
    _rollback_works(ws, pid, snap)

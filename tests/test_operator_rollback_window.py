# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "folders" fixture as its argument)
"""No door writes between an operator rollback's later-write check and its restore.

Up to the 5.0.4 review ``apply_engine.rollback`` checked that nothing it
restores changed after the apply and then restored, with no lock between the
two steps. A door that wrote in that window lost its write and the rollback
reported success: on Markdown a new decision in the restored file was gone,
on Postgres a landed row another door rewrote went back to its before-image.

The test forces the interleave: right after the check passes, another door
(a second process) starts its write. The door must wait for the restore, and
then either its write stands or the store refuses it as stale; it is never
told it succeeded while its write is lost. The Postgres leg reads
``MIND_MEM_TEST_PG_DSN`` and skips without it.
"""

from __future__ import annotations

import multiprocessing
import os
import time

import pytest
from _write_workers import other_cas_worker, other_writer_worker
from test_apply_rollback_rows import _decision, folders  # noqa: F401  (a fixture)
from test_operator_rollback_integrity import _applied, _rollback

from mind_mem import apply_engine
from mind_mem.storage import get_block_store

TARGET, NEW = "D-20261201-001", "D-20261202-001"
EDIT = "rewritten by another door in the rollback window"
#: Seconds the window stays open after the check; a door that is not blocked finishes well inside it.
WINDOW = 1.5


@pytest.fixture(scope="module")
def second_process():
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(1) as pool:
        pool.apply(time.sleep, (0,))  # the worker is up before a test times a window
        yield pool


def _door_in_the_window(monkeypatch, pool, worker, args) -> dict:
    """Right after the later-write check passes, start *worker* in the second process and keep the window open."""
    real, door = apply_engine.later_write_refusal, {}

    def check_then_door(ws, snap_dir):
        got = real(ws, snap_dir)
        if got[0] is None and "result" not in door:
            door["result"] = pool.apply_async(worker, (args,))
            door["result"].wait(WINDOW)
            door["done_inside_the_window"] = door["result"].ready()
        return got

    monkeypatch.setattr(apply_engine, "later_write_refusal", check_then_door)
    return door


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_markdown_a_decision_written_in_the_window_is_kept(folders, second_process, monkeypatch):
    path = folders[0]
    ts, new_id = _applied(path, TARGET, "alpha")
    door = _door_in_the_window(monkeypatch, second_process, other_writer_worker, (path, _decision(NEW, "Landed by another door.")))
    ok, out = _rollback(path, ts)
    assert ok, out
    door["result"].get(timeout=60)  # the door's write reports success ...
    assert get_block_store(path).get_by_id(NEW) is not None, "the rollback removed a decision another door wrote in its window"
    assert door["done_inside_the_window"] is False, "the door wrote between the later-write check and the restore"
    assert get_block_store(path).get_by_id(new_id) is None and get_block_store(path).get_by_id(TARGET)["Status"] == "active"


@pytest.mark.parametrize("folders", ["postgres"], indirect=True)
def test_postgres_a_landed_row_rewritten_in_the_window_is_never_lost_silently(folders, second_process, monkeypatch):
    path = folders[0]
    ts, new_id = _applied(path, TARGET, "alpha")
    door = _door_in_the_window(monkeypatch, second_process, other_cas_worker, (path, TARGET, EDIT))
    ok, out = _rollback(path, ts)
    assert ok, out
    reply = door["result"].get(timeout=60)
    target = get_block_store(path).get_by_id(TARGET)
    if reply == "ok":  # the door was told its write stands: it must be stored
        assert target.get("Rationale") == EDIT, "the door was told its write succeeded and the rollback undid it"
    else:
        assert reply == "stale" and target["Status"] == "active"  # refused after the restore: the caller knows
    assert door["done_inside_the_window"] is False, "the door wrote between the later-write check and the restore"
    assert get_block_store(path).get_by_id(new_id) is None


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_markdown_a_file_another_door_created_in_the_window_is_not_removed(folders, monkeypatch):
    path = folders[0]
    ts, _new_id = _applied(path, TARGET, "alpha")
    created = os.path.join(path, "decisions", "NOTES-FROM-ANOTHER-DOOR.md")
    real = apply_engine.later_write_refusal

    def check_then_new_file(ws, snap_dir):
        got = real(ws, snap_dir)
        if got[0] is None:  # a file no snapshot lists, created after the check: not one the apply created
            with open(created, "w", encoding="utf-8") as handle:
                handle.write("[D-20261203-001]\nStatement: Written by another door.\nStatus: active\n")
        return got

    monkeypatch.setattr(apply_engine, "later_write_refusal", check_then_new_file)
    ok, out = _rollback(path, ts)
    assert ok, out
    assert os.path.isfile(created), "the rollback's orphan sweep removed a file another door created in its window"

# Copyright 2026 STARGA, Inc.
"""A WAL crash replay puts back only the records the crashed op wrote; every other record stays.

Up to the 5.0.4 review the replay of a pending entry copied the entry's
backup over its whole target file. A record another door wrote into that file
after the crash and before the next apply replayed the log was gone, and the
apply that replayed it reported success.

An entry now journals each record its op writes (with the digest of what it
wrote) before the write lands, and a replay of a Markdown target puts back
only those records that still hold what the op wrote.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import threading
import time

import pytest
from test_apply_rollback_rows import _decision, _propose_mode, _seed, _stage

from mind_mem import apply_engine, wal_legacy
from mind_mem.backup_restore import WAL
from mind_mem.block_store import _locate_block_in_text
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init
from mind_mem.rollback_rows import _APPLY
from mind_mem.storage import get_block_store

OP, OTHER, NEW = "D-20261201-001", "D-20261201-002", "D-20261202-001"


def _workspace(tmp_path, monkeypatch) -> str:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    _propose_mode(path)
    _seed(path, [(OP, "The alpha service uses plan 1."), (OTHER, "The bravo service uses plan 2.")])
    return path


def _door(path: str, block: dict) -> None:
    """Another door writes *block* (own thread, own admission: no part of any apply)."""

    def run() -> None:
        with get_gate(path).admit_proposal(proposal_id="OTHER", content="[]", actor="other-door"):
            get_block_store(path).write_block(block)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()


def _crashed_op(path: str, rationale: str) -> None:
    """An apply's op rewrites OP under a pending WAL entry, and the process dies before the entry closes."""
    target = os.path.join(path, "decisions", "DECISIONS.md")
    token = _APPLY.set({"ws": path})  # as in an apply: its snapshot names the workspace before any op begins
    try:
        WAL(path).begin("update_field", target, "{}")
        with get_gate(path).admit_proposal(proposal_id="CRASHED", content="[]", actor="apply_engine"):
            get_block_store(path).write_block({**get_block_store(path).get_by_id(OP), "Rationale": rationale})
    finally:
        _APPLY.reset(token)


def _text(path: str, block_id: str) -> str | None:
    with open(os.path.join(path, "decisions", "DECISIONS.md"), encoding="utf-8") as handle:
        found = _locate_block_in_text(handle.read(), block_id)
    return None if found is None else found[2]


def test_a_record_another_door_wrote_before_the_replay_survives_the_next_apply(tmp_path, monkeypatch):
    path = _workspace(tmp_path, monkeypatch)
    target = os.path.join(path, "decisions", "DECISIONS.md")
    with open(target, encoding="utf-8") as handle:
        WAL(path).begin("write", target, handle.read())  # a crash leaves this entry pending
    _door(path, _decision(NEW, "Landed by another door after the crash."))
    proposal_id, _new_id = _stage(path, OTHER, "bravo")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ok, message = apply_engine.apply_proposal(path, proposal_id)
    assert ok, message
    assert "WAL: Replayed 1 pending entry" in out.getvalue()  # the replay ran in this apply
    assert get_block_store(path).get_by_id(NEW) is not None, "the WAL replay removed a record another door wrote"


def test_the_replay_puts_back_the_crashed_ops_record_and_keeps_every_other_door_write(tmp_path, monkeypatch):
    path = _workspace(tmp_path, monkeypatch)
    seed_op = _text(path, OP)
    _crashed_op(path, "half-done write of the crashed op")
    _door(path, _decision(NEW, "Landed by another door after the crash."))
    _door(path, {**get_block_store(path).get_by_id(OTHER), "Rationale": "edited by another door after the crash"})
    assert WAL(path).replay() == 1
    assert _text(path, OP) == seed_op, "the crashed op's write was not put back"
    assert get_block_store(path).get_by_id(NEW) is not None
    assert get_block_store(path).get_by_id(OTHER)["Rationale"] == "edited by another door after the crash"
    assert WAL(path).pending_count() == 0


def test_a_record_of_the_crashed_op_that_another_door_rewrote_after_the_crash_is_kept(tmp_path, monkeypatch):
    path = _workspace(tmp_path, monkeypatch)
    _crashed_op(path, "half-done write of the crashed op")
    _door(path, {**get_block_store(path).get_by_id(OP), "Rationale": "rewritten by another door after the crash"})
    assert WAL(path).replay() == 1
    assert get_block_store(path).get_by_id(OP)["Rationale"] == "rewritten by another door after the crash"


def _as_503_wrote_it(path: str) -> str:
    """Rewrite the one pending entry as 5.0.3 wrote it: no record list. Returns its file."""
    folder = WAL(path).wal_dir
    (name,) = [n for n in os.listdir(folder) if n.endswith(".json")]
    with open(os.path.join(folder, name), encoding="utf-8") as handle:
        entry = json.load(handle)
    entry.pop("records")
    entry.pop("watch", None)
    entry["content"] = json.dumps({"op": "update_field", "target": OP, "field": "Rationale"})
    with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
        json.dump(entry, handle)
    return os.path.join(folder, name)


def test_a_503_entry_goes_back_the_old_way_when_no_other_door_wrote_its_file(tmp_path, monkeypatch):
    path = _workspace(tmp_path, monkeypatch)
    target = os.path.join(path, "decisions", "DECISIONS.md")
    with open(target, "rb") as handle:
        seed = handle.read()
    _crashed_op(path, "half-done write of the crashed op")
    _as_503_wrote_it(path)
    assert WAL(path).replay() == 1
    with open(target, "rb") as handle:
        assert handle.read() == seed, "the 5.0.3 entry was counted as replayed, but its op's record did not go back"
    assert WAL(path).pending_count() == 0


def test_a_503_entry_is_refused_with_its_reason_when_another_door_wrote_its_file(tmp_path, monkeypatch):
    path = _workspace(tmp_path, monkeypatch)
    _crashed_op(path, "half-done write of the crashed op")
    entry_file = _as_503_wrote_it(path)
    _door(path, _decision(NEW, "Landed by another door after the crash."))
    assert WAL(path).replay() == 0
    with open(entry_file, encoding="utf-8") as handle:
        assert NEW in json.load(handle)["replay_refused"], "the refusal names no reason"
    assert WAL(path).pending_count() == 1, "the refused entry was closed"
    assert get_block_store(path).get_by_id(NEW) is not None, "a whole-file restore removed another door's record"


def test_a_door_write_of_the_same_content_after_the_crash_is_kept(tmp_path, monkeypatch):
    path = _workspace(tmp_path, monkeypatch)
    _crashed_op(path, "half-done write of the crashed op")
    _door(path, dict(get_block_store(path).get_by_id(OP)))  # the same content the crashed op wrote
    assert WAL(path).replay() == 1
    assert get_block_store(path).get_by_id(OP)["Rationale"] == "half-done write of the crashed op", "the replay undid a door's write"
    left = [n for n in os.listdir(WAL(path).wal_dir) if n.endswith((".watch", ".later"))]
    assert left == [], f"the crashed apply's watch files stayed: {left}"


def test_a_replay_with_no_door_write_still_puts_the_crashed_ops_record_back(tmp_path, monkeypatch):
    path = _workspace(tmp_path, monkeypatch)
    seed_op = _text(path, OP)
    _crashed_op(path, "half-done write of the crashed op")
    _door(path, {**get_block_store(path).get_by_id(OTHER), "Rationale": "a door wrote another record"})
    assert WAL(path).replay() == 1
    assert _text(path, OP) == seed_op


def test_an_entry_whose_watch_is_not_an_apply_watch_is_refused(tmp_path, monkeypatch):
    path = _workspace(tmp_path, monkeypatch)
    _crashed_op(path, "half-done write of the crashed op")
    folder = WAL(path).wal_dir
    (name,) = [n for n in os.listdir(folder) if n.endswith(".json")]
    with open(os.path.join(folder, name), encoding="utf-8") as handle:
        entry = json.load(handle)
    with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
        json.dump({**entry, "watch": "../../decisions/DECISIONS"}, handle)
    assert WAL(path).replay() == 0, "a replay read a watch outside its folder"
    assert WAL(path).pending_count() == 1
    assert get_block_store(path).get_by_id(OP)["Rationale"] == "half-done write of the crashed op"


@pytest.mark.parametrize("rationale", ["rewritten by another door after the crash", None])
def test_a_503_entry_is_refused_when_a_door_wrote_the_crashed_ops_own_record(tmp_path, monkeypatch, rationale):
    path = _workspace(tmp_path, monkeypatch)
    _crashed_op(path, "half-done write of the crashed op")
    entry_file = _as_503_wrote_it(path)
    door_wrote = {**get_block_store(path).get_by_id(OP), **({"Rationale": rationale} if rationale else {})}
    _door(path, door_wrote)  # None: the same content the crashed op wrote
    assert WAL(path).replay() == 0, "a 5.0.3 entry went back whole over a door's write of its own record"
    with open(entry_file, encoding="utf-8") as handle:
        assert "decisions/DECISIONS.md" in json.load(handle)["replay_refused"], "the refusal names no file"
    assert WAL(path).pending_count() == 1
    assert get_block_store(path).get_by_id(OP)["Rationale"] == door_wrote["Rationale"]


def test_a_503_entry_is_refused_when_its_file_was_written_long_after_its_op(tmp_path, monkeypatch):
    path = _workspace(tmp_path, monkeypatch)
    target = os.path.join(path, "decisions", "DECISIONS.md")
    _crashed_op(path, "half-done write of the crashed op")
    entry_file = _as_503_wrote_it(path)
    later = time.time() + 2 * wal_legacy.OP_WRITE_WINDOW
    os.utime(target, (later, later))  # a write no door of this release marked (one made before the upgrade)
    with open(target, "rb") as handle:
        live = handle.read()
    assert WAL(path).replay() == 0
    with open(entry_file, encoding="utf-8") as handle:
        assert "last written" in json.load(handle)["replay_refused"]
    with open(target, "rb") as handle:
        assert handle.read() == live


def test_a_503_replay_reads_its_entry_again_under_the_file_lock(tmp_path, monkeypatch):
    path = _workspace(tmp_path, monkeypatch)
    target = os.path.realpath(os.path.join(path, "decisions", "DECISIONS.md"))
    _crashed_op(path, "half-done write of the crashed op")
    entry_file = _as_503_wrote_it(path)
    with open(entry_file, encoding="utf-8") as handle:
        first_read = json.load(handle)
    _door(path, {**get_block_store(path).get_by_id(OP), "Rationale": "a door wrote after the replay's first read"})
    wal = WAL(path)
    assert not wal_legacy.replay_legacy_entry(wal, first_read["id"], entry_file, first_read, target)
    assert get_block_store(path).get_by_id(OP)["Rationale"] == "a door wrote after the replay's first read"

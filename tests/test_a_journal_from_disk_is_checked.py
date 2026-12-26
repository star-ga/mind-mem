# Copyright 2026 STARGA, Inc.
"""An undo journal is data from disk: one that names another place settles nothing, stays, and is reported with its reason.

A journal is planted in the WAL folder of a workspace, with one header field or
one record path that leads out of it. Every door that settles (server start,
``wal-replay``, ``apply-undo``, a rejection, an approval) must change no file
outside of the WAL folder and leave the journal as it is. ``wal-status`` names
the reason, and ``wal-resolve --keep-live`` closes it.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
from typing import Any

import pytest
from test_apply_rollback_rows import _stage
from test_landed_text_is_verified import CORPUS, OLD, OTHER, _apply, ws  # noqa: F401  (ws: a fixture)

from mind_mem import apply_engine, undo_journal, wal_resolve
from mind_mem.apply_engine import find_proposal
from mind_mem.apply_settle import reject_settled, settle_at_start

SNAP = "20261226-000001"
PROPOSED = os.path.join("intelligence", "proposed", "EDITS_PROPOSED.md")


def _head(path: str, **changes: Any) -> dict[str, Any]:
    head = {"k": "head", "token": "t", "ws": os.path.realpath(path), "snap_id": SNAP, "pid": 1}
    head |= {"proposal_id": "P-20261226-900", "source_file": os.path.join(os.path.realpath(path), PROPOSED)}
    return {k: v for k, v in (head | changes).items() if v is not None}


def _plant(path: str, status: str, head: dict[str, Any], *lines: dict[str, Any], name: str = "planted") -> str:
    journal = undo_journal.journal_path(path, name)
    os.makedirs(os.path.dirname(journal), exist_ok=True)
    rows = [head, *lines, {"k": "status", "status": status}]
    with open(journal, "w", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(row) + "\n" for row in rows))
    return journal


def _files(root: str) -> dict[str, str]:
    """``{path: sha256}`` of every file under *root*, the journals too; not the locks, the logs and the ignore file of the WAL."""
    out = {}
    for folder, _dirs, names in os.walk(root):
        for name in names:
            full = os.path.join(folder, name)
            if not name.endswith((".lock", ".log", ".gitignore")) and os.path.isfile(full):
                with open(full, "rb") as handle:
                    out[os.path.relpath(full, root)] = hashlib.sha256(handle.read()).hexdigest()
    return out


def _changed(root: str, before: dict[str, str]) -> list[str]:
    now = _files(root)
    return sorted(name for name in before.keys() | now.keys() if before.get(name) != now.get(name))


def _settle_by_every_door(path: str, snap_id: str) -> list[tuple[bool, str]]:
    with contextlib.redirect_stdout(io.StringIO()):
        settle_at_start(path)
        return [wal_resolve.wal_replay(path), wal_resolve.apply_undo(path, snap_id)]


def _victim(path: str, tmp_path: Any) -> str:
    other = str(tmp_path / "victim")
    shutil.copytree(path, other, symlinks=True)
    return other


CAPTURE = {"k": "cap", "id": OTHER, "first": True, "before": f"[{OTHER}]\nStatement: planted\n"}
CAPTURE |= {"before_wid": "", "wrote": "", "wrote_wid": ""}
HEADS: dict[str, dict[str, Any]] = {
    "no workspace": {"ws": None},
    "another workspace": {"ws": "<victim>"},
    "a proposal file outside": {"source_file": "<victim>/" + PROPOSED},
    "a proposal file over dots": {"source_file": "<ws>/../victim/" + PROPOSED},
    "a snapshot over dots": {"snap_id": "../../../victim/intelligence/applied"},
    "an absolute snapshot": {"snap_id": "<victim>"},
    "a snapshot in a snapshot": {"snap_id": "a/b"},
    "a snapshot with a backslash": {"snap_id": "..\\victim"},
    "the snapshot folder itself": {"snap_id": "."},
    "the folder above": {"snap_id": ".."},
    "no snapshot": {"snap_id": None},
}


@pytest.mark.parametrize("status", ["running", "undo_pending", "committed", "undone"])
@pytest.mark.parametrize("name", HEADS)
def test_a_header_that_names_another_place_settles_nothing(ws: str, tmp_path: Any, name: str, status: str) -> None:  # noqa: F811
    victim = _victim(ws, tmp_path)
    fields = {k: v and v.replace("<victim>", victim).replace("<ws>", ws) for k, v in HEADS[name].items()}
    head = _head(ws, **fields)
    journal = _plant(ws, status, head)
    before = _files(str(tmp_path))
    replies = _settle_by_every_door(ws, str(head.get("snap_id") or ""))
    assert _changed(str(tmp_path), before) == [], "a settle wrote with a journal that names another place"
    assert not any(ok for ok, _message in replies), replies
    (row,) = [row for row in wal_resolve.wal_status(ws) if row["kind"] == "undo_journal"]
    assert row["entry"] == os.path.basename(journal) and row["refused"], row
    assert wal_resolve.wal_resolve(ws, row["entry"], keep_live=True)[0] and undo_journal.pending(ws) == []


@pytest.mark.parametrize("door", ["apply", "rollback"])
@pytest.mark.parametrize("line", ["record", "created file"])
def test_a_path_that_leaves_the_workspace_settles_nothing(ws: str, tmp_path: Any, line: str, door: str) -> None:  # noqa: F811
    _victim(ws, tmp_path)
    where = os.path.join("..", "victim", CORPUS)
    planted = {**CAPTURE, "where": where} if line == "record" else {"k": "file", "where": where, "created": True, "trail": 1}
    inside = {**CAPTURE, "where": CORPUS}
    _plant(ws, "undo_pending", _head(ws, door=door), planted, inside)
    before = _files(str(tmp_path))
    replies = _settle_by_every_door(ws, SNAP)
    assert _changed(str(tmp_path), before) == [] and not any(ok for ok, _message in replies), replies
    assert "outside" in wal_resolve.wal_status(ws)[0]["refused"]


def test_the_command_line_shows_the_reason(ws: str, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    from mind_mem import mm_cli

    _plant(ws, "undo_pending", _head(ws, ws=None))
    capsys.readouterr()
    assert mm_cli.main(["wal-status", ws]) == 0
    assert "names no workspace" in capsys.readouterr().out
    ok, message = wal_resolve.apply_undo(ws, SNAP)
    assert not ok and "names no workspace" in message and "wal-resolve" in message


def test_a_refused_journal_keeps_its_own_proposal_open_and_no_other(ws: str) -> None:  # noqa: F811
    pid, _new_id = _stage(ws, OLD, "alpha")
    _plant(ws, "undo_pending", _head(ws, ws=None, proposal_id=pid))
    done = reject_settled(ws, pid, "the text of it is wrong")
    assert "not settled" in done.error and find_proposal(ws, pid)[0]["Status"] == "staged"
    other, _new_id = _stage(ws, OTHER, "bravo")
    assert reject_settled(ws, other, "the text of it is wrong").error == ""


def test_a_rollback_does_not_close_a_planted_journal(ws: str) -> None:  # noqa: F811
    snap, _new_id = _apply(ws)
    planted = _plant(ws, "undone", _head(ws, ws=None, snap_id=snap, door="rollback"))
    with contextlib.redirect_stdout(io.StringIO()):
        assert apply_engine.rollback(ws, snap, reason="test of the rollback")
    assert undo_journal.pending(ws) == [planted]


def test_a_sealed_state_with_the_name_of_another_snapshot_is_refused(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The apply of an older release recorded no digest of its sealed state, so the state itself must be checked."""
    from mind_mem import governance_gate

    monkeypatch.setattr(governance_gate, "text_metadata", lambda *_a: {})
    snap, _new_id = _apply(ws)
    sealed = os.path.join(ws, "intelligence", "applied", snap, undo_journal.SEALED)
    with open(sealed, encoding="utf-8") as handle:
        data = json.load(handle)
    data["header"]["snap_id"] = "../../../planted"
    with open(sealed, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert not apply_engine.rollback(ws, snap, reason="test of the rollback")
    assert "names another snapshot" in out.getvalue()


def test_a_rollback_in_a_moved_folder_leaves_a_journal_that_a_replay_can_finish(ws: str, tmp_path: Any) -> None:  # noqa: F811
    snap, _new_id = _apply(ws)
    moved = str(tmp_path / "moved")
    shutil.move(ws, moved)
    sealed, _why = undo_journal.load_sealed(os.path.join(moved, "intelligence", "applied", snap))
    assert sealed is not None
    undo_journal.reopen(moved, sealed, "rollback")
    assert wal_resolve.wal_status(moved)[0].get("refused") is None
    assert wal_resolve.wal_replay(moved)[0] and undo_journal.pending(moved) == []


@pytest.mark.skipif(os.name != "posix", reason="links")
def test_a_linked_journal_is_not_followed(ws: str, tmp_path: Any) -> None:  # noqa: F811
    real = tmp_path / "elsewhere.jsonl"
    journal = _plant(ws, "undo_pending", _head(ws))
    shutil.move(journal, real)
    os.symlink(real, journal)
    before = real.read_bytes()
    _settle_by_every_door(ws, SNAP)
    assert wal_resolve.wal_resolve(ws, os.path.basename(journal), keep_live=True)[0]
    assert real.read_bytes() == before and undo_journal.pending(ws) == []


def _entry(path: str, name: str, **fields: Any) -> str:
    """A pending per-op entry of 5.0.3 whose live file equals its copy, so a replay closes it and removes the copy."""
    folder = os.path.join(path, ".mind-mem-wal")
    os.makedirs(folder, exist_ok=True)
    entry = {"id": name, "operation": "op", "target": CORPUS.replace(os.sep, "/"), "status": "pending", "backup": f"{name}.backup"}
    with open(os.path.join(folder, f"{name}.json"), "w", encoding="utf-8") as handle:
        json.dump(entry | fields, handle)
    shutil.copy(os.path.join(path, CORPUS), os.path.join(folder, f"{name}.backup"))
    return folder


def test_an_entry_with_plain_names_still_closes(ws: str) -> None:  # noqa: F811
    folder = _entry(ws, "wal-1")
    assert wal_resolve.wal_replay(ws)[0]
    assert not [name for name in os.listdir(folder) if name.startswith("wal-1")]


@pytest.mark.parametrize("field", ["backup", "id"])
def test_an_entry_of_another_place_removes_and_changes_nothing(ws: str, tmp_path: Any, field: str) -> None:  # noqa: F811
    victim = _victim(ws, tmp_path)
    if field == "id":
        _entry(victim, "wal-1")
    _entry(ws, "wal-1", **{field: {"backup": "../../victim/decisions/DECISIONS.md", "id": "../../victim/.mind-mem-wal/wal-1"}[field]})
    before = _files(str(tmp_path))
    replies = _settle_by_every_door(ws, SNAP)
    assert _changed(str(tmp_path), before) == [] and not replies[0][0], replies
    (row,) = wal_resolve.wal_status(ws)
    assert row["entry"] == "wal-1" and row["refused"]
    assert wal_resolve.wal_resolve(ws, "wal-1", keep_live=True)[0] and wal_resolve.wal_status(ws) == []
    assert [name for name in _changed(str(tmp_path), before) if name.startswith("victim")] == []


def test_a_journal_with_a_broken_line_is_named_and_blocks_no_other(ws: str) -> None:  # noqa: F811
    _plant(ws, "undo_pending", _head(ws), {"k": "cap", "id": OTHER})
    ok, message = wal_resolve.wal_replay(ws)
    assert not ok and "wal-status" in message
    assert wal_resolve.wal_status(ws)[0]["status"] == "unreadable"

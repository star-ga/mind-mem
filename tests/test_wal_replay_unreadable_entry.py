# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "ws" fixture as its argument)
"""A WAL entry file that cannot be read never stops the replay: it is counted, logged and named, and the good entries settle.

The replay runs at the start of each apply and in ``mm wal-replay``. An
entry that is not UTF-8 text, that nests too deep for the JSON reader, that a
crash cut short, or that cannot be opened at all counts as failed, logs
``wal_entry_unreadable`` with its file name, and the replay settles the
pending entry beside it. ``mm wal-replay`` then reports the entry as
unreadable instead of raising.

Each reply names each such entry by its file name with the one step that
settles it, ``mm wal-resolve <ws> <entry> --keep-live`` (never ``--restore``:
no copy can be read): the stderr ``WAL:`` line and the reply of an apply, and
``mm wal-replay``, which exits 1 while the entry is there. The step, run as
printed, keeps the file's bytes unchanged under ``resolved/<entry>/``.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
from typing import Any

import pytest
from operator_cli import mm
from test_apply_rollback_rows import _stage
from test_wal_replay_per_record import OP, OTHER, _legacy_entry, ws  # noqa: F401  (ws is a fixture)

from mind_mem import apply_engine, wal_resolve, write_ahead_log

BAD = {
    "not-utf8.json": b'{"id": "not-utf8", "status": "pending", "note": "\xff\xfe"}',
    "too-deep.json": b"[" * 200_000 + b"]" * 200_000,
    "cut-short.json": b'{"id": "cut-short", "status": "pen',
    "a-folder.json": None,  # a folder with an entry's name: opening it raises an OSError
}


class _Spy:
    """A logger that records each error and info event with its fields."""

    def __init__(self) -> None:
        self.errors: list[tuple[str, dict[str, Any]]] = []
        self.infos: list[tuple[str, dict[str, Any]]] = []

    def error(self, event: str, **fields: Any) -> None:
        self.errors.append((event, fields))

    def info(self, event: str, **fields: Any) -> None:
        self.infos.append((event, fields))


def _plant(ws: str, name: str) -> str:
    """One good pending 5.0.3 entry (its file equals its copy, so it closes) and one entry file that cannot be read."""
    wal, entry_id, _target = _legacy_entry(ws, change=False)
    path, content = os.path.join(wal.wal_dir, name), BAD[name]
    if content is None:
        os.makedirs(path)
    else:
        with open(path, "wb") as handle:
            handle.write(content)
    return entry_id


@pytest.mark.parametrize("name", sorted(BAD))
def test_the_replay_counts_an_unreadable_entry_as_failed_and_settles_the_good_one(ws, monkeypatch, name) -> None:
    entry_id = _plant(ws, name)
    spy = _Spy()
    monkeypatch.setattr(write_ahead_log, "_log", spy)
    wal = write_ahead_log.WAL(ws)
    assert wal.replay() == 1, "the good pending entry was not settled"
    assert not os.path.exists(os.path.join(wal.wal_dir, entry_id + ".json"))
    assert ("wal_entry_unreadable", name) in [(event, fields.get("entry")) for event, fields in spy.errors], spy.errors
    assert ("wal_replay_complete", {"entries": 1, "failed": 1}) in spy.infos, spy.infos
    assert (wal.pending_count(), wal.unreadable_count()) == (0, 1)


@pytest.mark.parametrize("name", sorted(BAD))
def test_mm_wal_replay_names_an_unreadable_entry_and_settles_the_good_one(ws, name) -> None:
    entry_id = _plant(ws, name)
    ok, message = wal_resolve.wal_replay(ws)
    assert not ok, message
    assert message.startswith("settled 1") and "still pending: 0 entry(ies)" in message and "1 unreadable" in message, message
    assert not os.path.exists(os.path.join(ws, ".mind-mem-wal", entry_id + ".json"))


def _apply(ws: str, target: str, who: str, monkeypatch) -> tuple[bool, str, str]:
    """Stage and apply one proposal (no no-touch window between two applies): ``(ok, reply, stderr)``."""
    monkeypatch.setattr(apply_engine, "check_no_touch_window", lambda _ws: (True, "planted: no window"))
    pid, _new = _stage(ws, target, who)
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        ok, reply = apply_engine.apply_proposal(ws, pid)
    return ok, reply, err.getvalue()


def _named(text: str, name: str) -> str:
    """The one part of *text* that names *name*; the step it gives must be ``--keep-live`` alone."""
    parts = [part for part in re.split(r"; |\n", text) if name in part]
    assert len(parts) == 1, f"{name} is not named once: {text}"
    assert "--restore" not in parts[0], f"--restore is offered for an entry with no readable copy: {parts[0]}"
    return parts[0]


@pytest.mark.parametrize("name", sorted(BAD))
def test_each_reply_names_an_unreadable_entry_with_its_step_and_the_step_keeps_its_bytes(ws, monkeypatch, name) -> None:
    entry_id = _plant(ws, name)
    step = f"mm wal-resolve {ws} {name} --keep-live"
    ok, reply, err = _apply(ws, OTHER, "delta", monkeypatch)
    assert ok, reply
    assert not os.path.exists(os.path.join(ws, ".mind-mem-wal", entry_id + ".json")), "the good pending entry was not settled"
    assert f"`{step}`" in _named(reply, name), "the apply reply does not name the entry with its step: " + reply
    wal_line = [line for line in err.splitlines() if line.strip().startswith("WAL:") and name in line]
    assert len(wal_line) == 1 and f"`{step}`" in _named(wal_line[0], name), "stderr has no WAL line for the entry: " + err
    replay = mm("wal-replay", ws)
    assert replay.code == 1 and f"`{step}`" in _named(replay.out, name), replay
    printed = re.findall(r"`(mm wal-resolve [^`]*)`", _named(reply, name))
    assert printed == [step], printed
    run = mm(*printed[0].split()[1:])  # the step as the reply prints it, in the same state
    assert run.code == 0, run
    replay = mm("wal-replay", ws)
    assert replay.code == 0 and "nothing is pending" in replay.out, replay
    ok, reply, _err = _apply(ws, OP, "echo", monkeypatch)
    assert ok and name not in reply and "still pending" not in reply, reply
    kept = os.path.join(ws, ".mind-mem-wal", "resolved", name, name)
    if BAD[name] is None:
        assert os.path.isdir(kept), "the folder is not kept under resolved/"
    else:
        with open(kept, "rb") as handle:
            assert handle.read() == BAD[name], "the bytes of the unreadable entry were not kept unchanged"


def _refusal(ws: str, name: str) -> str:
    """The whole reply of ``mm wal-resolve`` for an unreadable entry with any option but ``--keep-live`` alone."""
    step = f"mm wal-resolve {ws} {name} --keep-live"
    return f"WAL entry {name} cannot be read: `{step}`; --restore does not apply to it: no copy can be read; nothing was done\n"


def _settled_by_the_printed_step(ws: str, text: str, name: str) -> None:
    """Run the one ``mm wal-resolve`` step that *text* prints for *name*, as printed: it exits 0 and keeps the bytes."""
    printed = re.findall(r"`(mm wal-resolve [^`]*)`", _named(text, name))
    assert printed == [f"mm wal-resolve {ws} {name} --keep-live"], printed
    run = mm(*printed[0].split()[1:])
    assert run.code == 0, run
    kept = os.path.join(ws, ".mind-mem-wal", "resolved", name, name)
    if BAD[name] is None:
        assert os.path.isdir(kept), "the folder is not kept under resolved/"
        return
    with open(kept, "rb") as handle:
        assert handle.read() == BAD[name], "the bytes of the unreadable entry were not kept unchanged"


@pytest.mark.parametrize("name", sorted(BAD))
@pytest.mark.parametrize("options", [["--restore", "D-1=abc"], [], ["--keep-live", "--restore", "D-1=abc"], ["--restore", "x"]])
def test_wal_resolve_of_an_unreadable_entry_without_keep_live_alone_refuses_and_names_the_step(ws, name, options) -> None:
    _plant(ws, name)
    run = mm("wal-resolve", ws, name, *options)
    assert (run.code, run.out) == (1, _refusal(ws, name)), run
    assert os.path.lexists(os.path.join(ws, ".mind-mem-wal", name)), "a refused step moved the entry"
    _settled_by_the_printed_step(ws, run.out, name)


@pytest.mark.parametrize("name", sorted(BAD))
def test_mm_record_integrity_exits_1_and_names_an_unreadable_entry_with_its_step_until_it_is_settled(ws, name) -> None:
    _plant(ws, name)
    run = mm("record-integrity", ws)
    step = f"mm wal-resolve {ws} {name} --keep-live"
    pending = [line for line in run.out.splitlines() if "pending" in line]
    assert run.code == 1 and pending == [f"  pending: WAL entry {name} cannot be read: `{step}`"], run
    _settled_by_the_printed_step(ws, run.out, name)
    assert mm("record-integrity", ws).code == 0, "the survey stays loud after the step settled the entry"

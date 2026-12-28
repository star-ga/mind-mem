# Copyright 2026 STARGA, Inc.
"""A file that was swapped inside one tick of the clock is seen where an answer about it guards something.

The stamps are held equal here, which is the worst case: the new file got the inode, the size and the times of the old one.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest

from mind_mem import admissibility, file_stamp, workspace_registry
from mind_mem.admissibility import live_statuses, workspace_release_ids
from mind_mem.init_workspace import init
from mind_mem.spec_binding import SpecBindingManager
from mind_mem.sqlite_index import build_index

BLOCK = "[D-20260101-001]\nDate: 2026-01-01\nStatus: {}\nStatement: the kiln\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    init(str(tmp_path / "ws"))
    for cache in (admissibility._LIVE_STATUS_CACHE, admissibility._RELEASE_CACHE, workspace_registry._parsed):
        cache.clear()
    for module in (file_stamp, workspace_registry):
        monkeypatch.setattr(module, "stamp", lambda st: (1,))
    return tmp_path / "ws"


def _later(monkeypatch: pytest.MonkeyPatch) -> None:
    real = time.time_ns
    monkeypatch.setattr(file_stamp.time, "time_ns", lambda: real() + 10 * file_stamp.REST_NS)


def _status(ws: Path) -> Any:
    return live_statuses(str(ws)).get("D-20260101-001")


@pytest.mark.parametrize("rest", [False, True])
def test_the_status_of_a_swapped_file_is_read(ws: Path, monkeypatch: pytest.MonkeyPatch, rest: bool) -> None:
    if rest:
        _later(monkeypatch)
    build_index(str(ws))  # the live statuses are asked only beside an index that is older than the files
    path = ws / "decisions" / "DECISIONS.md"
    path.write_text(BLOCK.format("active"), encoding="utf-8")
    assert _status(ws) == "active"
    path.write_text(BLOCK.format("denied"), encoding="utf-8")
    assert _status(ws) == ("active" if rest else "denied"), "at rest the kept answer is taken: the control of this test"


@pytest.mark.parametrize("rest", [False, True])
def test_a_folder_that_got_a_record_is_seen(ws: Path, monkeypatch: pytest.MonkeyPatch, rest: bool) -> None:
    if rest:
        _later(monkeypatch)
    path = ws / "decisions" / "DECISIONS.md"
    text = BLOCK.format("active")
    path.write_text("#" * len(text), encoding="utf-8")
    assert not workspace_registry._holds_block(str(path))
    path.write_text(text, encoding="utf-8")
    assert workspace_registry._holds_block(str(path)) is not rest


def test_a_file_is_at_rest_only_after_two_seconds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "f"
    path.write_text("x", encoding="utf-8")
    assert not file_stamp.at_rest(os.stat(path))
    os.utime(path, ns=(0, 0))
    if os.name == "posix":
        assert not file_stamp.at_rest(os.stat(path)), "a time that somebody set back does not hide the change"
    os.utime(path, (time.time() + 9999, time.time() + 9999))
    assert not file_stamp.at_rest(os.stat(path)), "a time in the future says nothing"
    os.utime(path)
    _later(monkeypatch)
    assert file_stamp.at_rest(os.stat(path))


def test_a_changed_file_is_parsed_one_time_and_a_swap_is_seen(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The start of an encrypted store costs a key: the steps of one search share the answer about a file that changed just now."""
    real, parsed = admissibility.start_reader, []
    monkeypatch.setattr(admissibility, "start_reader", lambda root: parsed.append(root) or real(root))
    monkeypatch.setattr(admissibility, "release_ids", lambda blocks: frozenset(str(b["Status"]) for b in blocks))
    path = ws / "decisions" / "DECISIONS.md"
    path.write_text(BLOCK.format("active"), encoding="utf-8")
    assert [workspace_release_ids(str(ws)) for _ in range(3)] == [{"active"}] * 3 and len(parsed) == 1
    path.write_text(BLOCK.format("denied"), encoding="utf-8")
    assert workspace_release_ids(str(ws)) == {"denied"} and len(parsed) == 2


def test_a_swapped_binding_is_read(tmp_path: Path) -> None:
    config = tmp_path / "mind-mem.json"
    config.write_text("{}", encoding="utf-8")
    manager = SpecBindingManager(str(tmp_path))
    manager.bind(str(config))
    assert manager.get_binding() is manager.get_binding(), "the control: the same bytes are not parsed again"
    path = Path(manager._binding_path)
    text = path.read_text(encoding="utf-8")
    old = manager.get_binding().spec_hash
    path.write_text(text.replace(old, old[::-1]), encoding="utf-8")
    assert manager.get_binding().spec_hash == old[::-1]

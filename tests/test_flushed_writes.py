# Copyright 2026 STARGA, Inc.
"""What a write replaced is on the disk before the write is answered: the bytes before the rename, the names after it."""

from __future__ import annotations

import errno
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from _sealed_ws import GOOD, forget
from test_sealed_list import DECISIONS, _write, ws  # noqa: F401 - the fixture

from mind_mem.backup_restore import backup_workspace, restore_workspace
from mind_mem.block_store import _atomic_write
from mind_mem.encryption import EncryptionManager
from mind_mem.sealed_list import LIST
from mind_mem.storage import get_block_store

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="the names of open files are read from /proc")

Event = tuple[str, str, str]


def _events(monkeypatch: pytest.MonkeyPatch, act: Callable[[], object]) -> list[Event]:
    """Each flush, replace and new folder of *act*, in order: ``("flush", path, "")``, ``("replace", from, to)``."""
    seen: list[Event] = []
    real_sync, real_replace, real_mkdir = os.fsync, os.replace, os.mkdir

    def fsync(fd: int) -> None:
        seen.append(("flush", os.readlink(f"/proc/self/fd/{fd}"), ""))
        real_sync(fd)

    def replace(src, dst) -> None:
        seen.append(("replace", str(src), str(dst)))
        real_replace(src, dst)

    def mkdir(path, *args, **kwargs) -> None:
        real_mkdir(path, *args, **kwargs)
        seen.append(("folder", str(path), ""))

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fsync)
        patch.setattr(os, "replace", replace)
        patch.setattr(os, "mkdir", mkdir)
        act()
    return seen


def _flushed(seen: list[Event], src: str, dst: str) -> tuple[bool, bool]:
    """Whether the bytes were flushed before the replace of *dst* by *src*, and its folder after it."""
    at = seen.index(("replace", src, dst))
    return ("flush", src, "") in seen[:at], ("flush", os.path.dirname(dst), "") in seen[at:]


def test_a_block_write_flushes_its_file_and_the_folder(tmp_path: Path, monkeypatch) -> None:
    path = str(tmp_path / "decisions" / "DECISIONS.md")
    seen = _events(monkeypatch, lambda: _atomic_write(path, "text\n"))
    src = next(src for kind, src, dst in seen if kind == "replace" and dst == path)
    assert _flushed(seen, src, path) == (True, True)


def test_every_replace_of_a_sealed_write_is_flushed(ws: Path, monkeypatch) -> None:  # noqa: F811
    seen = _events(monkeypatch, lambda: _write(ws))
    replaced = [(src, dst) for kind, src, dst in seen if kind == "replace" and dst in (str(ws / DECISIONS), str(ws / LIST))]
    assert len(replaced) > 4
    for src, dst in replaced:
        assert _flushed(seen, src, dst) == (True, True), dst


def test_the_name_of_the_folder_of_the_list_is_flushed(ws: Path, monkeypatch) -> None:  # noqa: F811
    shutil.rmtree(ws / os.path.dirname(LIST))
    forget(ws)
    for path in (ws / DECISIONS, ws / "tasks" / "TASKS.md"):
        path.unlink()
    seen = _events(monkeypatch, lambda: get_block_store(str(ws)).get_all())
    at = seen.index(("folder", str(ws / os.path.dirname(LIST)), ""))
    assert ("flush", str(ws), "") in seen[at:]


@pytest.mark.parametrize("keys", ["the same keys", "other keys"])
def test_a_forced_restore_flushes_each_file_and_each_move(ws: Path, tmp_path: Path, monkeypatch, keys: str) -> None:  # noqa: F811
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    if keys == "other keys":
        EncryptionManager(str(ws), GOOD).rotate_key(GOOD)
    seen = _events(monkeypatch, lambda: restore_workspace(str(ws), archive, force=True))
    written = [(src, dst) for kind, src, dst in seen if kind == "replace" and ".restore-" in src]
    moved = [(at, src, dst) for at, (kind, src, dst) in enumerate(seen) if kind == "replace" and ".mind-mem-aside" in dst]
    assert len(written) >= 2 and bool(moved) == (keys == "other keys")
    for src, dst in written:
        assert _flushed(seen, src, dst) == (True, True), dst
    for at, src, dst in moved:
        later = [path for kind, path, _to in seen[at:] if kind == "flush"]
        assert os.path.dirname(dst) in later, dst
        assert os.path.dirname(src) in later or ".mind-mem-keys" in dst, src
    for at, (kind, path, _to) in enumerate(seen):
        if kind == "folder" and ".mind-mem-aside" in path:
            assert ("flush", os.path.dirname(path), "") in seen[at:], path


@pytest.mark.skipif(os.name != "posix", reason="the names of a folder are flushed on POSIX")
@pytest.mark.parametrize("links", [True, False], ids=["two names", "a file system with one name for a file"])
def test_a_file_that_goes_aside_has_its_new_name_on_the_disk_before_the_old_one_goes(tmp_path: Path, monkeypatch, links: bool) -> None:
    from mind_mem import restore_plan

    here, there = tmp_path / "here", tmp_path / "aside" / "here"
    there.parent.mkdir()
    here.write_text("the text", encoding="utf-8")
    steps: list[str] = []
    real_remove, real_flush = os.remove, restore_plan.flush_folder

    def refused(*_args: object) -> None:
        raise OSError(errno.EPERM, "no second name")

    monkeypatch.setattr(os, "remove", lambda path: (steps.append("old name goes"), real_remove(path)))
    monkeypatch.setattr(restore_plan, "flush_folder", lambda folder: (steps.append(f"flush {Path(folder).name}"), real_flush(folder)))
    if not links:
        monkeypatch.setattr(os, "link", refused)
    restore_plan._move(str(here), str(there))
    assert there.read_text(encoding="utf-8") == "the text" and not here.exists()
    if links:
        assert steps == ["flush aside", "old name goes", f"flush {tmp_path.name}"]


@pytest.mark.skipif(os.name != "posix", reason="a file gets a second name on POSIX")
def test_a_text_that_an_editor_saves_during_the_move_is_not_removed(tmp_path: Path, monkeypatch) -> None:
    from mind_mem import restore_plan

    here, there = tmp_path / "here", tmp_path / "aside" / "here"
    there.parent.mkdir()
    here.write_text("the old text", encoding="utf-8")

    def an_editor_saves(_folder: str) -> None:
        fresh = tmp_path / "fresh"
        fresh.write_text("the text of the editor", encoding="utf-8")
        os.replace(fresh, here)

    monkeypatch.setattr(restore_plan, "flush_folder", an_editor_saves)
    restore_plan._move(str(here), str(there))
    assert there.read_text(encoding="utf-8") == "the old text" and here.read_text(encoding="utf-8") == "the text of the editor"

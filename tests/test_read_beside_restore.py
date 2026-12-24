# Copyright 2026 STARGA, Inc.
"""A read beside a restore gives every block or a refusal: never a part of the blocks as if it were all.

A forced restore of an archive with other keys moves the present files aside and then writes its own, so for a moment a
file is in neither place. A read in that moment gave 0, 2 or 3 of 4 blocks and no word.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS, SEALED, backup, fewer_rounds, make, other_keys, tree

from mind_mem import backup_restore, key_guard, restore_watch
from mind_mem.aside import ASIDE_DIR
from mind_mem.backup_restore import restore_workspace
from mind_mem.storage import get_block_store
from mind_mem.storage.corpus_files import corpus_files, start_reader
from mind_mem.storage.refusal import StoreRefused


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fewer_rounds(monkeypatch)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE_FILE", raising=False)
    return make(tmp_path / "ws", "first")


def _elsewhere(run) -> object:
    """What *run* gives in a thread of its own, which holds no lock of this one."""
    out: list = []

    def body() -> None:
        try:
            out.append(run())
        except StoreRefused as exc:
            out.append(exc)

    thread = threading.Thread(target=body)
    thread.start()
    thread.join(30)
    return out[0]


def _with_other_keys(ws: Path) -> str:
    archive = backup(ws)
    other_keys(ws)
    return archive


def _at_the_first_write(monkeypatch, run) -> list:
    """Calls *run* once, when the present files are aside and none of the archive is written."""
    real, out = backup_restore.write_file, []

    def write(*args):
        if not out:
            out.append(run())
        return real(*args)

    monkeypatch.setattr(backup_restore, "write_file", write)
    return out


def _count(ws: Path) -> int:
    return len(get_block_store(str(ws)).get_all())


def _by_the_seam(ws: Path) -> int:
    paths, read = corpus_files(str(ws))
    return sum(len(read(path)) for path in paths)


@pytest.mark.parametrize("read", [_count, _by_the_seam])
def test_a_read_in_the_middle_refuses_when_the_restore_does_not_end(ws: Path, monkeypatch, read) -> None:
    archive, whole = _with_other_keys(ws), read(ws)
    monkeypatch.setattr(key_guard, "READER_WAIT", 0.2)
    said = _at_the_first_write(monkeypatch, lambda: _elsewhere(lambda: read(ws)))
    restore_workspace(str(ws), archive, force=True)
    assert isinstance(said[0], StoreRefused) and said[0].cause == "keys_changed", said
    assert "restore" in str(said[0])
    assert read(ws) == whole


def test_a_read_in_the_middle_waits_and_then_has_every_block(ws: Path, monkeypatch) -> None:
    archive, whole, out = _with_other_keys(ws), _count(ws), []
    thread = threading.Thread(target=lambda: out.append(_count(ws)))

    def start() -> bool:
        thread.start()
        thread.join(0.3)
        return thread.is_alive()

    waited = _at_the_first_write(monkeypatch, start)
    restore_workspace(str(ws), archive, force=True)
    thread.join(30)
    assert waited == [True] and out == [whole]


def test_a_read_that_began_before_refuses(ws: Path) -> None:
    archive = _with_other_keys(ws)
    paths, read = corpus_files(str(ws))
    read(paths[0])
    restore_workspace(str(ws), archive, force=True)
    for path in paths:
        with pytest.raises(StoreRefused, match="open it again") as said:
            read(path)
        assert said.value.cause == "keys_changed"


def test_a_plain_file_of_the_archive_is_not_added_to_an_older_read(ws: Path) -> None:
    plain = ws / "decisions" / "PLAIN.md"
    plain.write_text("[D-20260101-009]\nStatement: a plain text of the archive\n", encoding="utf-8")
    archive = _with_other_keys(ws)
    read = start_reader(str(ws))
    restore_workspace(str(ws), archive, force=True)
    with pytest.raises(StoreRefused, match="open it again"):
        read(str(plain))


def test_a_file_that_is_aside_is_not_a_file_with_no_block(ws: Path, monkeypatch) -> None:
    archive = _with_other_keys(ws)
    read = start_reader(str(ws))
    said = _at_the_first_write(monkeypatch, lambda: _elsewhere(lambda: read(str(ws / SEALED[0]))))
    restore_workspace(str(ws), archive, force=True)
    assert isinstance(said[0], StoreRefused) and said[0].cause == "keys_changed", said


def test_a_store_that_stays_open_names_the_restore_and_not_a_damaged_file(ws: Path) -> None:
    archive, store = _with_other_keys(ws), get_block_store(str(ws))
    restore_workspace(str(ws), archive, force=True)
    for _ in range(2):
        with pytest.raises(StoreRefused, match="open it again") as said:
            store.get_all()
        assert said.value.cause == "keys_changed"


def test_nobody_waits_for_a_restore_that_was_killed(ws: Path) -> None:
    archive = _with_other_keys(ws)
    (ws / ASIDE_DIR).mkdir()
    (ws / ASIDE_DIR / restore_watch.RUNNING).touch()
    assert _count(ws)
    restore_workspace(str(ws), archive, force=True)
    assert not (ws / ASIDE_DIR / restore_watch.RUNNING).exists()


def test_the_mark_goes_when_the_restore_fails(ws: Path, monkeypatch) -> None:
    archive = _with_other_keys(ws)

    def fail(*_args):
        raise OSError("no space")

    monkeypatch.setattr(backup_restore, "write_file", fail)
    with pytest.raises(OSError, match="aside"):
        restore_workspace(str(ws), archive, force=True)
    assert [p.name for p in (ws / ASIDE_DIR).iterdir() if not p.is_dir()] == []


def test_a_read_leaves_nothing_behind(ws: Path) -> None:
    before = tree(ws)
    assert _count(ws) and tree(ws) == before
    assert not (ws / ASIDE_DIR).exists() and (ws / KEYS).is_dir()

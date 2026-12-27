# Copyright 2026 STARGA, Inc.
"""What somebody without the passphrase can put into a workspace, and a list or a record that says nothing: each one refuses,
and none of them locks the owner out."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS
from test_sealed_list import DECISIONS, IDS, TASKS, _ids, _plaintext, _text, _write, old, ws  # noqa: F401 - the fixtures
from test_sealed_list_ways_around import ALL_IDS, _accepts, _known, _mm, _refuses, logged  # noqa: F401 - the fixture

from mind_mem import sealed_window
from mind_mem.backup_restore import backup_workspace, restore_workspace
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.mcp.tools.memory_ops import memory_health
from mind_mem.sealed_list import LIST
from mind_mem.sealed_text import append_text, text_of
from mind_mem.storage import get_block_store
from mind_mem.storage.refusal import StoreRefused


def _counter(ws: Path) -> int:  # noqa: F811
    return int(json.loads((ws / LIST).read_bytes().split(b"\n")[0])["counter"])


def _plant_a_list(folder: Path, counter: object) -> None:
    (folder / LIST).parent.mkdir(exist_ok=True)
    (folder / LIST).write_text(f'{{"counter": {counter}, "files": {{}}, "format": 1}}\n{"0" * 64}\n', encoding="ascii")


def _no_sealed_file(ws: Path) -> None:  # noqa: F811
    """Each sealed file is moved to a folder that no walk enters, and a plain text stands in its place."""
    away = ws / ".mind-mem-aside" / "x"
    away.mkdir(parents=True)
    for rel in (DECISIONS, TASKS):
        (ws / rel).rename(away / Path(rel).name)
        (ws / rel).write_text(_text(rel, "planted"), encoding="utf-8")
    shutil.rmtree(ws / "intelligence" / "applied", ignore_errors=True)


# -- a list that no key of the owner made ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("seen", [True, False], ids=["an account that saw a list", "a first look"])
@pytest.mark.parametrize("more", [0, 7, 999_999])
def test_an_empty_list_with_a_false_mac_is_refused(ws: Path, more: int, seen: bool) -> None:  # noqa: F811
    before = _counter(ws)
    _no_sealed_file(ws)
    _plant_a_list(ws, before + more)
    if not seen:
        _known(ws).unlink()
    record = _known(ws).read_bytes() if seen else None
    _refuses(ws)
    with pytest.raises(StoreRefused):
        _write(ws)
    assert (_known(ws).read_bytes() if _known(ws).exists() else None) == record, "a counter of such a list is kept nowhere"


@pytest.mark.parametrize("counter", ["9" * 4300, "9" * 5000, str(2**63), "-1"], ids=["4300 digits", "5000", "2 ** 63", "negative"])
def test_a_planted_counter_locks_nobody_out(ws: Path, tmp_path: Path, counter: str) -> None:  # noqa: F811
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    right = (ws / LIST).read_bytes()
    _plant_a_list(ws, counter)
    _refuses(ws)
    (ws / LIST).write_bytes(right)
    assert _ids(ws) == ALL_IDS
    _plant_a_list(ws, counter)
    _accepts(ws)
    _plant_a_list(ws, counter)
    restore_workspace(str(ws), archive, force=True)
    assert _ids(ws) == ALL_IDS
    _write(ws)


def test_an_empty_list_of_another_passphrase_is_taken_by_the_account_that_knows_it_as_empty(ws: Path, monkeypatch) -> None:  # noqa: F811
    """Nothing is sealed and the owner sets another passphrase. Another account cannot know it: one command ends its refusal."""
    for rel in (DECISIONS, TASKS):
        EncryptionManager(str(ws), GOOD).decrypt_file_in_place(str(ws / rel))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "another long passphrase of the owner")
    assert _ids(ws) == ALL_IDS
    _known(ws).unlink()
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "a third long passphrase of the owner")
    _refuses(ws)
    _accepts(ws)


@pytest.mark.parametrize("more", [0, 1, 900])
def test_an_account_that_last_saw_nothing_sealed_takes_no_false_list(ws: Path, tmp_path: Path, monkeypatch, more: int) -> None:  # noqa: F811
    """Another account sealed the files since. Only the very list that this account knows is taken when its MAC does not fit."""
    for rel in (DECISIONS, TASKS):
        EncryptionManager(str(ws), GOOD).decrypt_file_in_place(str(ws / rel))
    monkeypatch.setenv("MIND_MEM_WORKSPACE_REGISTRY", str(tmp_path / "other account"))
    assert _ids(ws) == ALL_IDS
    monkeypatch.setenv("MIND_MEM_WORKSPACE_REGISTRY", str(tmp_path / "first account"))
    for rel in (DECISIONS, TASKS):
        EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / rel))
    counter = _counter(ws)
    _no_sealed_file(ws)
    _plant_a_list(ws, counter + more)
    for account in ("other account", "first account"):
        monkeypatch.setenv("MIND_MEM_WORKSPACE_REGISTRY", str(tmp_path / account))
        _refuses(ws)


# -- a list nearer to the file ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("keys", [False, True], ids=["a list", "a list and a key folder"])
def test_a_nearer_list_does_not_hide_the_one_of_the_workspace(ws: Path, keys: bool) -> None:  # noqa: F811
    (ws / TASKS).write_text(_text(TASKS, "planted"), encoding="utf-8")
    with pytest.raises(StoreRefused):
        text_of(str(ws / TASKS))
    _plant_a_list(ws / "tasks", 1)
    if keys:
        (ws / "tasks" / KEYS).mkdir()
        (ws / "tasks" / KEYS / "salt").write_bytes(bytes(32))
    with pytest.raises(StoreRefused):
        text_of(str(ws / TASKS))
    with pytest.raises(StoreRefused):
        append_text(str(ws / TASKS), "of the owner\n")
    assert "of the owner" not in (ws / TASKS).read_text(encoding="utf-8")


def test_a_key_folder_above_a_plain_text_does_not_hide_the_list(ws: Path) -> None:  # noqa: F811
    (ws / TASKS).write_text(_text(TASKS, "planted"), encoding="utf-8")
    (ws / "tasks" / KEYS).mkdir()
    (ws / "tasks" / KEYS / "salt").write_bytes(bytes(32))
    with pytest.raises(StoreRefused):
        text_of(str(ws / TASKS))


# -- a link that leads back ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("door", [False, True], ids=["by its path", "through a link"])
def test_a_folder_that_is_a_link_to_the_workspace_refuses(ws: Path, tmp_path: Path, door: bool) -> None:  # noqa: F811
    (ws / "decisions").rename(ws / ".old")
    (ws / "decisions").symlink_to(".")
    (ws / "DECISIONS.md").write_text(_text(DECISIONS, "planted"), encoding="utf-8")
    (tmp_path / "door").symlink_to(ws)
    with pytest.raises(StoreRefused):
        get_block_store(str(tmp_path / "door" if door else ws)).get_by_id(IDS[DECISIONS])


# -- a restore that does not overwrite -------------------------------------------------------------------------------------------


def _deleted(ws: Path, first: bytes) -> None:  # noqa: F811
    (ws / LIST).unlink()


def _older(ws: Path, first: bytes) -> None:  # noqa: F811
    (ws / LIST).write_bytes(first)


def _false(ws: Path, first: bytes) -> None:  # noqa: F811
    _plant_a_list(ws, 10**6)


@pytest.mark.parametrize("change", [_deleted, _older, _false])
def test_a_restore_without_force_does_not_end_the_refusal(ws: Path, tmp_path: Path, change: Callable[[Path, bytes], None]) -> None:  # noqa: F811
    first = (ws / LIST).read_bytes()
    _write(ws)
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    _plaintext(ws)
    change(ws, first)
    _refuses(ws)
    restore_workspace(str(ws), archive)
    _refuses(ws)
    restore_workspace(str(ws), archive, force=True)
    assert _ids(ws) == ALL_IDS and _mm("seal", "check") == 0


def test_a_restore_keeps_what_an_older_list_says_of_a_file_that_the_backup_does_not_hold(ws: Path, tmp_path: Path) -> None:  # noqa: F811
    (ws / TASKS).rename(tmp_path / "away.md")
    _accepts(ws)
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    (tmp_path / "away.md").rename(ws / TASKS)
    _accepts(ws)
    older = (ws / LIST).read_bytes()
    _write(ws)
    (ws / LIST).write_bytes(older)
    (ws / TASKS).write_text(_text(TASKS, "planted"), encoding="utf-8")
    restore_workspace(str(ws), archive)
    _refuses(ws)
    with pytest.raises(StoreRefused, match="tasks/TASKS.md"):
        text_of(str(ws / TASKS))


# -- the record in the home ------------------------------------------------------------------------------------------------------


def test_a_home_that_cannot_be_reached_refuses_no_first_start(old: Path, tmp_path: Path, monkeypatch, logged) -> None:  # noqa: F811
    (tmp_path / "file").write_text("x", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE_REGISTRY", str(tmp_path / "file" / "below"))
    assert _ids(old) == ALL_IDS and _ids(old) == ALL_IDS
    assert [said for said in logged if "sealed_list_record_not_kept" in said]


@pytest.mark.parametrize("record", ["", "{", '{"counter": "9"}', '{"counter": true}'])
def test_a_damaged_record_is_said_and_a_missing_list_still_refuses(ws: Path, record: str, logged) -> None:  # noqa: F811
    _known(ws).write_text(record, encoding="utf-8")
    assert _ids(ws) == ALL_IDS
    assert [said for said in logged if "sealed_list_seen_for_the_first_time" in said]
    _known(ws).write_text(record, encoding="utf-8")
    (ws / LIST).unlink()
    _refuses(ws)


# -- a write window --------------------------------------------------------------------------------------------------------------


def test_a_text_that_is_put_there_during_a_write_stops_the_write(ws: Path, monkeypatch) -> None:  # noqa: F811
    real = sealed_window.note_write

    def planted(path: str, fresh: str) -> None:
        if path.endswith("DECISIONS.md"):
            _plaintext(ws)
        real(path, fresh)

    monkeypatch.setattr("mind_mem.block_store.note_write", planted)
    with pytest.raises(StoreRefused):
        _write(ws)
    monkeypatch.setattr("mind_mem.block_store.note_write", real)
    _refuses(ws)
    assert not has_magic((ws / DECISIONS).read_bytes()), "the planted text got no seal"


# -- who can read the list, and what a report says -------------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_the_list_keeps_the_mode_that_the_owner_gave_it(ws: Path) -> None:  # noqa: F811
    assert (ws / LIST).stat().st_mode & 0o777 == 0o600 and (ws / LIST).parent.stat().st_mode & 0o777 == 0o700
    (ws / LIST).chmod(0o640)
    _write(ws)
    assert (ws / LIST).stat().st_mode & 0o777 == 0o640


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_a_workspace_that_a_group_reads_gets_a_list_that_the_group_reads(old: Path) -> None:  # noqa: F811
    (old / KEYS).chmod(0o750)
    (old / KEYS / "salt").chmod(0o640)
    assert _ids(old) == ALL_IDS
    assert (old / LIST).stat().st_mode & 0o777 == 0o640 and (old / LIST).parent.stat().st_mode & 0o777 == 0o750


def test_a_health_report_says_that_there_is_no_list(old: Path, capsys) -> None:  # noqa: F811
    (old / "tasks" / "other.md").write_bytes(b"MMENC1" + bytes(80))
    assert "no list of the sealed files" in memory_health() and "tasks/other.md" in memory_health()
    _mm("doctor")
    assert "tasks/other.md" in json.loads(capsys.readouterr().out)["sealed_files"]
    _mm("seal", "accept")
    capsys.readouterr()
    assert "no list of the sealed files" not in memory_health()


def test_a_walk_knows_the_temporary_file_of_a_sealed_write(tmp_path: Path) -> None:
    from mind_mem import sealed_walk
    from mind_mem.file_share import create_beside

    handle, path = create_beside(tmp_path / "DECISIONS.md", prefix=sealed_walk.TEMP_PREFIX)
    os.close(handle)
    assert sealed_walk._TEMP.fullmatch(os.path.basename(path))


# -- a read that is stopped --------------------------------------------------------------------------------------------------------


def test_a_read_writes_the_opened_text_to_no_file(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """A program that is killed in a read leaves what it wrote: so it writes nothing."""
    store = get_block_store(str(ws))
    before = {block["_id"]: block for block in store.get_all()}
    opened: list[object] = []
    real = os.open

    def seen(path, flags, *args, **kwargs):
        if flags & (os.O_WRONLY | os.O_RDWR) and not str(path).endswith(".lock"):
            opened.append(path)
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(tempfile, "mkstemp", lambda **_more: pytest.fail("a read made a temporary file"))
    monkeypatch.setattr(os, "open", seen)
    assert {block["_id"]: block for block in store.get_all()} == before and set(before) == ALL_IDS
    assert store.get_by_id(IDS[DECISIONS])["Statement"] == "the first plank"
    assert opened == []


@pytest.mark.parametrize("ending", ["\r\n", "\r"])
def test_a_sealed_text_with_other_line_ends_reads_as_a_plain_one(ws: Path, ending: str) -> None:  # noqa: F811
    path = ws / TASKS
    EncryptionManager(str(ws), GOOD).decrypt_file_in_place(str(path))
    path.write_bytes(_text(TASKS, "é second").replace("\n", ending).encode())
    plain = {b["_id"]: b for b in get_block_store(str(ws)).get_all()}[IDS[TASKS]]
    EncryptionManager(str(ws), GOOD).encrypt_file(str(path))
    assert has_magic(path.read_bytes())
    assert {b["_id"]: b for b in get_block_store(str(ws)).get_all()}[IDS[TASKS]] == plain


def test_doctor_removes_the_copies_that_stopped_reads_of_an_earlier_version_left(ws: Path, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    from mind_mem.store_modes import drop_opened_copies

    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    names = (".mm-decrypt-ab12cd_9.md", ".mm-decrypt-new00000.md", ".mm-decrypt-notes.md", "notes.md")
    for name in names:
        (folder / name).write_text("plain", encoding="utf-8")
        if "new" not in name:
            os.utime(folder / name, (1, 1))
    (folder / ".mm-decrypt-link0000.md").symlink_to(folder / "notes.md")
    assert drop_opened_copies() == 1 and drop_opened_copies() == 0
    assert {entry.name for entry in folder.iterdir()} == {*names[1:], ".mm-decrypt-link0000.md"}
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "no such folder"))
    assert drop_opened_copies() == 0

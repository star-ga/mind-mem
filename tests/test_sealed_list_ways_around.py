# Copyright 2026 STARGA, Inc.
"""The ways around the list of the sealed files: a link, a list that is gone or older, a list of a write window, a name."""

from __future__ import annotations

import builtins
import json
import os
import shutil
import unicodedata
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS, NEXT
from _stops import stops_at
from test_sealed_list import DECISIONS, IDS, PLAIN, TASKS, _delete, _ids, _plaintext, _write, old, ws  # noqa: F401 - the fixtures

from mind_mem import sealed_names
from mind_mem.backup_restore import backup_workspace, restore_workspace
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.mm_cli import main as mm
from mind_mem.sealed_list import LIST
from mind_mem.sealed_names import fold
from mind_mem.sealed_text import text_of
from mind_mem.storage import get_block_store
from mind_mem.storage.refusal import StoreRefused
from mind_mem.workspace_registry import _entry

ALL_IDS = {IDS[DECISIONS], IDS[TASKS], IDS[PLAIN]}
#: What this account knows of a workspace, outside of it.
NAME = "sealed"


def _mm(*argv: str) -> int:
    try:
        return mm(list(argv))
    except SystemExit as exc:
        return int(exc.code or 0)


@pytest.fixture
def logged(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The warnings of the list: the event and what it says."""
    from mind_mem.observability import StructuredLogger

    seen: list[str] = []
    monkeypatch.setattr(StructuredLogger, "warning", lambda self, event, **more: seen.append(f"{event} {more}"))
    return seen


def _known(ws: Path) -> Path:  # noqa: F811
    return Path(f"{_entry(str(ws))}.{NAME}")


def _refuses(ws: Path, *, checks: bool = True) -> str:  # noqa: F811
    """Every reader of *ws* refuses, names the way out, and the command that checks says it too."""
    with pytest.raises(StoreRefused) as said:
        _ids(ws)
    assert said.value.cause in ("sealed_files_changed", "decrypt_failed") and "mm seal accept" in str(said.value)
    assert not checks or _mm("seal", "check") == 1
    return str(said.value)


def _accepts(ws: Path) -> None:  # noqa: F811
    assert _mm("seal", "accept") == 0 and _mm("seal", "check") == 0
    _ids(ws)


# -- a link ----------------------------------------------------------------------------------------------------------------------


def _link_to_a_plain_text(ws: Path) -> None:  # noqa: F811
    _plaintext(ws)
    (ws / DECISIONS).rename(ws / ".x.md")
    os.symlink("../.x.md", ws / DECISIONS)


def _link_to_an_older_sealed_copy(ws: Path) -> None:  # noqa: F811
    copy = ws / "intelligence" / "applied" / "one" / "DECISIONS.md"
    copy.parent.mkdir(parents=True)
    copy.write_bytes((ws / DECISIONS).read_bytes())
    _write(ws)
    (ws / DECISIONS).unlink()
    os.symlink(copy, ws / DECISIONS)


def _link_to_nothing(ws: Path) -> None:  # noqa: F811
    (ws / DECISIONS).unlink()
    os.symlink("nowhere.md", ws / DECISIONS)


def _link_to_a_folder(ws: Path) -> None:  # noqa: F811
    _plaintext(ws)
    (ws / "decisions").rename(ws / ".planted")
    os.symlink(".planted", ws / "decisions")


@pytest.mark.skipif(os.name != "posix", reason="links")
@pytest.mark.parametrize("change", [_link_to_a_plain_text, _link_to_an_older_sealed_copy, _link_to_nothing, _link_to_a_folder])
def test_a_link_in_the_place_of_a_sealed_file_refuses(ws: Path, change: Callable[[Path], None]) -> None:  # noqa: F811
    change(ws)
    there = (ws / DECISIONS).read_bytes() if (ws / DECISIONS).exists() else None
    _refuses(ws)
    with pytest.raises(StoreRefused):
        _write(ws, "third")
    with pytest.raises(RuntimeError, match="a link stands in its place"):
        EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    if there is not None:
        with pytest.raises(StoreRefused):
            text_of(str(ws / DECISIONS))
        with pytest.raises(StoreRefused):
            EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / DECISIONS))
        assert (ws / DECISIONS).read_bytes() == there
    _accepts(ws)


@pytest.mark.skipif(os.name != "posix", reason="links")
def test_a_link_of_the_owner_to_a_sealed_file_reads_and_writes(ws: Path) -> None:  # noqa: F811
    (ws / DECISIONS).rename(ws / "decisions" / "2026.md")
    os.symlink("2026.md", ws / DECISIONS)
    _accepts(ws)
    _write(ws, "linked", 5)
    assert "D-20260101-005" in _ids(ws)


@pytest.mark.skipif(os.name != "posix", reason="links")
def test_a_workspace_behind_a_link_is_the_same_workspace(ws: Path, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    os.symlink(ws, tmp_path / "door")
    door = tmp_path / "door"
    assert _ids(door) == ALL_IDS
    _write(door)
    assert _ids(door) == ALL_IDS and _ids(ws) == ALL_IDS
    (ws / DECISIONS).rename(ws / ".x.md")
    _plaintext(ws)
    _refuses(door, checks=False)


# -- a list that is gone, or an older one ------------------------------------------------------------------------------------------


def _every_file_plain(ws: Path) -> None:  # noqa: F811
    for rel in (DECISIONS, TASKS):
        (ws / rel).write_text(f"[{IDS[rel]}]\nDate: 2026-01-01\nStatus: active\nStatement: planted\n", encoding="utf-8")


def _gone(ws: Path) -> None:  # noqa: F811
    shutil.rmtree(ws / os.path.dirname(LIST))


def _leads_nowhere(ws: Path) -> None:  # noqa: F811
    (ws / LIST).unlink()
    os.symlink("nowhere", ws / LIST)


@pytest.mark.parametrize("change", [_gone, _leads_nowhere])
def test_a_workspace_of_an_earlier_release_whose_list_is_deleted_refuses(old: Path, change) -> None:  # noqa: F811
    assert _ids(old) == ALL_IDS
    change(old)
    _plaintext(old)
    _refuses(old)
    _accepts(old)


def test_a_deleted_list_refuses_also_when_no_sealed_file_is_left(ws: Path) -> None:  # noqa: F811
    _every_file_plain(ws)
    _gone(ws)
    _refuses(ws)
    _accepts(ws)


def test_a_list_that_is_deleted_under_a_store_refuses_the_next_read(old: Path) -> None:  # noqa: F811
    store = get_block_store(str(old))
    assert {str(b["_id"]) for b in store.get_all()} == ALL_IDS
    _gone(old)
    _plaintext(old)
    with pytest.raises(StoreRefused):
        store.get_all()


def test_an_older_file_with_an_older_list_refuses_a_read_of_one_block(ws: Path) -> None:  # noqa: F811
    before = {rel: (ws / rel).read_bytes() for rel in (DECISIONS, LIST)}
    _write(ws)
    EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / PLAIN))
    for rel, data in before.items():
        (ws / rel).write_bytes(data)
    with pytest.raises(StoreRefused, match="older"):
        get_block_store(str(ws)).get_by_id(IDS[DECISIONS])
    _refuses(ws)
    _accepts(ws)


def _closed_to_others(path: Path) -> bool:
    """True when only the owner can open *path*. Windows has no such bits: there the profile folder of the user closes it."""
    return os.name != "posix" or path.stat().st_mode & 0o077 == 0


def test_another_account_takes_the_workspace_one_time_with_a_warning(ws: Path, logged) -> None:  # noqa: F811
    assert _ids(ws) == ALL_IDS and _closed_to_others(_known(ws))
    _known(ws).unlink()  # as on another machine
    logged.clear()
    assert _ids(ws) == ALL_IDS and _known(ws).is_file()
    assert [said for said in logged if "not_checked" in said]
    _gone(ws)
    _refuses(ws)


def test_two_accounts_on_one_workspace_never_lock_each_other(ws: Path, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    """One changes the files, takes them by hand and restores a backup; the other one reads after each step."""
    monkeypatch.setenv("MIND_MEM_WORKSPACE_REGISTRY", str(tmp_path / "one"))
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))

    def step(account: str) -> None:
        monkeypatch.setenv("MIND_MEM_WORKSPACE_REGISTRY", str(tmp_path / account))

    def by_hand() -> None:
        _plaintext(ws)
        _accepts(ws)

    def without_a_list() -> None:
        _gone(ws)
        _accepts(ws)

    acts = (lambda: _write(ws, "one"), by_hand, lambda: restore_workspace(str(ws), archive, force=True), without_a_list)
    for act in acts:
        step("two")
        assert _ids(ws) == ALL_IDS
        step("one")
        assert _ids(ws) == ALL_IDS
        act()
    step("two")
    assert _ids(ws) == ALL_IDS


def test_a_restore_of_an_older_backup_needs_no_other_step(ws: Path, tmp_path: Path) -> None:  # noqa: F811
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    _write(ws)
    EncryptionManager(str(ws), GOOD).rotate_key(GOOD)
    for gone in ("decisions", "tasks", KEYS, os.path.dirname(LIST)):  # the ledgers of a folder are known to this process
        shutil.rmtree(ws / gone)
    restore_workspace(str(ws), archive)
    assert _ids(ws) == ALL_IDS and _mm("seal", "check") == 0
    _write(ws, "after", 4)
    assert "D-20260101-004" in _ids(ws)


def test_a_new_workspace_in_the_place_of_a_deleted_one_names_one_command(ws: Path) -> None:  # noqa: F811
    shutil.rmtree(ws)
    for name in ("decisions", "tasks", "memory", "entities", "intelligence"):
        (ws / name).mkdir(parents=True)
    _plaintext(ws)
    assert _mm("seal", "accept") == 0
    assert _ids(ws) == {IDS[DECISIONS]}


def test_a_home_that_cannot_be_written_is_said_and_locks_nobody(ws: Path, tmp_path: Path, monkeypatch, logged) -> None:  # noqa: F811
    (tmp_path / "file").write_text("x", encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE_REGISTRY", str(tmp_path / "file" / "below"))
    assert _ids(ws) == ALL_IDS
    _write(ws)
    assert _ids(ws) == ALL_IDS
    assert [said for said in logged if "sealed_list_record_not_kept" in said]


# -- a list of a write window --------------------------------------------------------------------------------------------------------


def _lists_of_a_write(ws: Path, monkeypatch, write: Callable[[Path], None]) -> list[tuple[bytes, bytes]]:  # noqa: F811
    """Each list that *write* puts on the disk while a file is open in plain text, with the text that stands there."""
    from mind_mem import encryption

    caught, real = [], encryption._write_key_material

    def seen(path: str, data: bytes, **more: str) -> None:
        real(path, data, **more)
        if path.endswith(os.path.join(".mind-mem-sealed", "list")):
            files = json.loads(data.split(b"\n")[0])["files"]
            if any(entry.get("open") for entry in files.values()):
                caught.append((data, (ws / DECISIONS).read_bytes()))

    with monkeypatch.context() as patch:
        patch.setattr(encryption, "_write_key_material", seen)
        write(ws)
    return caught


def test_a_list_of_a_write_window_takes_no_other_text(ws: Path, monkeypatch) -> None:  # noqa: F811
    caught = _lists_of_a_write(ws, monkeypatch, _write)
    assert caught
    for data, _text in caught:
        with suppress(FileNotFoundError):
            _known(ws).unlink()  # also where nothing outside of the workspace knows the counter
        (ws / LIST).write_bytes(data)
        for planted in (b"[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: planted\n", b""):
            (ws / DECISIONS).write_bytes(planted)
            _refuses(ws)
            with pytest.raises(StoreRefused):
                _write(ws, "third")
            assert (ws / DECISIONS).read_bytes() == planted, "no write seals the planted text"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the stop is made in a forked child")
@pytest.mark.parametrize("step", ["write", "delete", "undo"])
def test_a_stop_in_the_window_leaves_a_text_that_the_list_knows(ws: Path, tmp_path: Path, step: str) -> None:  # noqa: F811
    act = {"write": _write, "delete": _delete, "undo": _opened_by_an_undo}[step]
    moment = opened = 0
    while True:
        moment += 1
        copy = tmp_path / f"copy{moment}"
        shutil.copytree(ws, copy)
        stopped = stops_at(lambda: act(copy), moment)
        for lock in copy.rglob("*.lock"):
            lock.unlink()
        opened += not has_magic((copy / DECISIONS).read_bytes())
        assert _ids(copy) >= {IDS[TASKS], IDS[PLAIN]}, f"moment {moment}"
        if moment % 5 == 0:
            EncryptionManager(str(copy), GOOD).rotate_key(NEXT)
            assert has_magic((copy / DECISIONS).read_bytes()) or not (copy / DECISIONS).read_bytes(), (
                "a rotation seals what a stop left open"
            )
        shutil.rmtree(copy)
        if not stopped:
            break
    assert opened > 3


def _opened_by_an_undo(ws: Path) -> None:  # noqa: F811
    from mind_mem.block_store import _atomic_write
    from mind_mem.rollback_window import unsealed

    path = str(ws / DECISIONS)
    with unsealed(str(ws), [path]):
        _atomic_write(path, (ws / DECISIONS).read_text(encoding="utf-8").replace("first", "undone"))


# -- no list that names a part of the files ---------------------------------------------------------------------------------------------


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads every folder")
@pytest.mark.parametrize("mode", [0o000, 0o644])
def test_a_folder_that_cannot_be_read_locks_no_file_after_an_upgrade(old: Path, mode: int, capfd, logged) -> None:  # noqa: F811
    shut = old / "other"
    shut.mkdir()
    (shut / "x").write_text("x", encoding="utf-8")
    shut.chmod(mode)
    try:
        for number in (1, 2):
            _write(old, "second", number)
            assert _ids(old) >= ALL_IDS and has_magic((old / DECISIONS).read_bytes())
        assert not (old / LIST).exists()
        assert [said for said in logged if "sealed_list_not_made" in said and "other" in said]
        capfd.readouterr()
        assert _mm("seal", "check") == 1 and "other" in capfd.readouterr().out
        assert _mm("seal", "accept") == 1 and "other" in capfd.readouterr().err
    finally:
        shut.chmod(0o755)
    assert _ids(old) >= ALL_IDS and _mm("seal", "check") == 0
    _plaintext(old)
    _refuses(old)


def test_a_file_of_another_key_locks_no_file_after_an_upgrade(old: Path, logged) -> None:  # noqa: F811
    data = (old / TASKS).read_bytes()
    (old / TASKS).write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    _write(old)
    assert get_block_store(str(old)).get_by_id(IDS[DECISIONS])["Statement"] == "the second plank"
    assert not (old / LIST).exists() and [said for said in logged if "tasks/TASKS.md" in said]
    (old / TASKS).write_bytes(data)  # its key is there now
    assert _ids(old) == ALL_IDS and (old / LIST).is_file()


def test_a_lock_that_a_stopped_program_left_stops_no_first_start(old: Path, monkeypatch) -> None:  # noqa: F811
    from mind_mem.mind_filelock import FileLock

    real = FileLock.__init__
    monkeypatch.setattr(FileLock, "__init__", lambda self, path, timeout=10.0, **more: real(self, path, timeout=min(timeout, 0.2), **more))
    lock = old / (LIST + ".lock")
    lock.parent.mkdir()
    lock.touch()
    assert _ids(old) == ALL_IDS and not (old / LIST).exists()
    _write(old)
    lock.unlink()
    assert _ids(old) == ALL_IDS and (old / LIST).is_file()


# -- names ------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["NFC", "NFD"])
def test_a_name_in_either_unicode_form_opens(old: Path, form: str) -> None:  # noqa: F811
    rel = unicodedata.normalize(form, "entities/caf\u00e9.md")
    (old / rel).write_text("[PRJ-001]\nDate: 2026-01-01\nStatus: active\nStatement: the cup\n", encoding="utf-8")
    EncryptionManager(str(old), GOOD).encrypt_file(str(old / rel))
    assert _ids(old) == ALL_IDS | {"PRJ-001"} and _mm("seal", "check") == 0
    _write(old)
    assert _ids(old) == ALL_IDS | {"PRJ-001"} and get_block_store(str(old)).get_by_id("nothing") is None
    other = unicodedata.normalize("NFC" if form == "NFD" else "NFD", rel)
    (old / rel).rename(old / other)  # as a sync program does
    assert _ids(old) == ALL_IDS | {"PRJ-001"} and _mm("seal", "check") == 0
    EncryptionManager(str(old), GOOD).rotate_key(GOOD)
    assert _ids(old) == ALL_IDS | {"PRJ-001"}
    (old / other).unlink()
    assert "gone" in _refuses(old)


def _names_as_on_macos(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """From now on a path below *root* opens the file that is there under another spelling of its name, as on macOS."""
    names, top = os.listdir, str(root)

    def there(path: object) -> object:
        if not isinstance(path, (str, os.PathLike)) or not os.fspath(path).startswith(top + os.sep):
            return path
        folder = top
        for part in os.fspath(path)[len(top) + 1 :].split(os.sep):
            try:
                same = [name for name in names(folder) if fold(name, True) == fold(part, True)]
            except OSError:
                same = []
            folder = os.path.join(folder, part if part in same or not same else same[0])
        return folder

    for place, name in ((os, "stat"), (os, "lstat"), (os, "open"), (builtins, "open"), (os, "remove"), (os, "unlink")):
        real = getattr(place, name)
        monkeypatch.setattr(place, name, lambda path, *args, _real=real, **kwargs: _real(there(path), *args, **kwargs))
    replace = os.replace
    monkeypatch.setattr(os, "replace", lambda src, dst, **kwargs: replace(there(src), there(dst), **kwargs))
    monkeypatch.setattr(sealed_names, "OPENS_EACH_SPELLING", True)


@pytest.mark.skipif(os.name != "posix", reason="Windows asks for its files with functions of its own")
@pytest.mark.parametrize("name, later", [("caf\u00e9", "cafe\u0301"), ("cafe\u0301", "caf\u00e9"), ("cup", "Cup")])
def test_one_file_is_not_two_where_each_spelling_opens_it(old: Path, name: str, later: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    path, renamed = (old / "entities" / f"{word}.md" for word in (name, later))
    path.write_text("[PRJ-001]\nDate: 2026-01-01\nStatus: active\nStatement: the cup\n", encoding="utf-8")
    EncryptionManager(str(old), GOOD).encrypt_file(str(path))
    path.rename(renamed)
    _names_as_on_macos(monkeypatch, old.parent)
    assert os.path.lexists(path) and _ids(old) == ALL_IDS | {"PRJ-001"}
    for _ in range(2):
        assert _mm("seal", "check") == 0
        EncryptionManager(str(old), GOOD).rotate_key(GOOD)
        assert _ids(old) == ALL_IDS | {"PRJ-001"}
    assert _mm("seal", "accept") == 0 and _mm("seal", "check") == 0 and _ids(old) == ALL_IDS | {"PRJ-001"}
    assert [entry for entry in os.listdir(old / "entities") if fold(entry, True) == fold(f"{name}.md", True)] == [f"{later}.md"]


@pytest.mark.skipif(os.name != "posix" or os.uname().sysname != "Linux", reason="two files whose names differ in the Unicode form")
def test_two_files_that_differ_in_the_unicode_form_are_two_files(old: Path) -> None:  # noqa: F811
    for number, form in enumerate(("NFC", "NFD"), 1):
        path = old / unicodedata.normalize(form, "entities/caf\u00e9.md")
        path.write_text(f"[PRJ-00{number}]\nDate: 2026-01-01\nStatus: active\nStatement: cup {number}\n", encoding="utf-8")
        EncryptionManager(str(old), GOOD).encrypt_file(str(path))
    assert _ids(old) == ALL_IDS | {"PRJ-001", "PRJ-002"} and _mm("seal", "check") == 0


@pytest.mark.skipif(os.name != "posix" or os.uname().sysname != "Linux", reason="a name that is no UTF-8")
def test_a_name_that_is_no_utf8_opens(old: Path) -> None:  # noqa: F811
    path = os.path.join(os.fsencode(old), b"entities", b"caf\xe9.md")
    with open(path, "wb") as handle:
        handle.write(b"[PRJ-001]\nDate: 2026-01-01\nStatus: active\nStatement: the cup\n")
    for _ in range(2):
        EncryptionManager(str(old), GOOD).encrypt_file(os.fsdecode(path))
        assert _ids(old) == ALL_IDS | {"PRJ-001"}


# -- a damaged list ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("damage", ["a byte over 127 in the MAC", "deep", "an entry that is no entry", "a folder"])
def test_a_damaged_list_is_a_refusal_and_never_an_empty_corpus(ws: Path, damage: str) -> None:  # noqa: F811
    body, _mac = (ws / LIST).read_bytes().split(b"\n", 1)
    if damage == "a folder":
        (ws / LIST).unlink()
        (ws / LIST).mkdir()
    else:
        deep, no_entry = b"[" * 200000, json.dumps({"counter": 9, "files": {DECISIONS: 1}}).encode() + b"\n" + b"0" * 64
        (ws / LIST).write_bytes({"deep": deep, "an entry that is no entry": no_entry}.get(damage, body + b"\n" + b"0" * 63 + b"\xe9\n"))
    for read in (_ids, lambda root: get_block_store(str(root)).get_by_id("nothing")):
        with pytest.raises(StoreRefused):
            read(ws)


def test_a_renamed_file_beside_a_damaged_list_can_be_accepted(ws: Path) -> None:  # noqa: F811
    (ws / LIST).write_bytes(b"\x00\x01")
    (ws / DECISIONS).rename(ws / "decisions" / "2026.md")
    _accepts(ws)
    assert _ids(ws) == ALL_IDS


# -- a restore puts things right ----------------------------------------------------


@pytest.mark.parametrize("change", [_every_file_plain, _gone, _leads_nowhere, lambda root: (root / LIST).write_bytes(b"\x00")])
def test_a_forced_restore_ends_each_refusal(ws: Path, tmp_path: Path, change) -> None:  # noqa: F811
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    change(ws)
    restore_workspace(str(ws), archive, force=True)
    assert _ids(ws) == ALL_IDS and _mm("seal", "check") == 0


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the stop is made in a forked child")
def test_a_second_restore_without_force_lists_what_the_first_one_wrote(ws: Path, tmp_path: Path) -> None:  # noqa: F811
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    half = 0
    for moment in range(1, 2000):
        new = tmp_path / f"new{moment}"
        stopped = stops_at(lambda: restore_workspace(str(new), archive), moment)
        for lock in new.rglob("*.lock"):
            lock.unlink()
        if not stopped:
            break
        if moment % 6 == 0 or half < 2:
            half += (new / DECISIONS).exists() != (new / TASKS).exists()
            restore_workspace(str(new), archive)
            assert _ids(new) == ALL_IDS, f"moment {moment}"
        shutil.rmtree(new, ignore_errors=True)
    assert half


def test_a_list_that_is_locked_stops_a_restore_before_its_first_write(ws: Path, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    from mind_mem import restore_files
    from mind_mem.key_guard import KeysBusy

    monkeypatch.setattr(restore_files, "LIST_WAIT", 0.2, raising=False)
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    _write(ws)
    before = {p: p.read_bytes() for p in ws.glob("*/*.md")}
    (ws / (LIST + ".lock")).touch()
    with pytest.raises(KeysBusy, match="nothing was written"):
        restore_workspace(str(ws), archive, force=True)
    assert {p: p.read_bytes() for p in ws.glob("*/*.md")} == before and (ws / KEYS / "salt").is_file()

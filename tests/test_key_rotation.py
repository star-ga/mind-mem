# Copyright 2026 STARGA, Inc.
"""A change of the passphrase loses no file: not at a stop, not on a full disk, not for a file that nobody named."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS, NEXT, SEALED, backup, fewer_rounds, forget, make, text
from _stops import full_disk_at, stops_at

from mind_mem import encryption, key_guard, key_rotation
from mind_mem.backup_restore import restore_workspace
from mind_mem.encryption import EncryptionManager, has_magic

ARCHIVE = "memory/archive-2025.md"
ALL = (*SEALED, ARCHIVE)
THIRD = "a-third-passphrase-of-the-test"
needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="the stop is made in a forked child")


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fewer_rounds(monkeypatch)
    monkeypatch.setattr(key_rotation, "START_WAIT", 0.2)
    root = make(tmp_path / "ws", "first")
    (root / ARCHIVE).write_bytes(text(ARCHIVE, "first"))
    EncryptionManager(str(root), GOOD).encrypt_file(str(root / ARCHIVE))
    return root


def _paths(ws: Path) -> list[str]:
    return [str(ws / rel) for rel in ALL]


def _opens(ws: Path, passphrase: str) -> list[str]:
    """The sealed files of *ws* that a start with *passphrase* opens; what they hold is checked."""
    manager, out = EncryptionManager(str(ws), passphrase), []
    for rel in ALL:
        data = (ws / rel).read_bytes()
        assert has_magic(data)
        try:
            held = manager.decrypt(data)
        except ValueError:
            continue
        assert held == text(rel, "first")
        out.append(rel)
    return out


def _clean(ws: Path) -> bool:
    """No second salt and no temporary file is left."""
    names = {p.name for p in ws.rglob("*") if p.is_file()}
    return not names & {"salt.next", "salt.previous"} and not any(name.endswith(".rotate.tmp") for name in names)


@needs_fork
def test_after_a_stop_at_any_moment_every_file_opens(ws: Path, tmp_path: Path) -> None:
    copy, moment, ended_by_a_start = tmp_path / "copy", 0, 0
    while True:
        moment += 1
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(ws, copy)
        forget(copy)
        if not stops_at(lambda: EncryptionManager(str(copy), GOOD).rotate_key(NEXT, _paths(copy)), moment):
            break
        for lock in copy.rglob("*.lock"):
            if not lock.read_bytes():  # a stop between the making of a lock and its owner's name: it counts as dead after a time
                os.utime(lock, (1, 1))
        old = _opens(copy, GOOD)
        new = _opens(copy, NEXT)
        assert set(old) | set(new) == set(ALL), f"moment {moment}"
        if new:
            assert new == list(ALL), f"moment {moment}: the new passphrase opens every file or none"
            assert (copy / KEYS / "salt").read_bytes() != (ws / KEYS / "salt").read_bytes(), "the start ended the rotation"
            ended_by_a_start += 1
            assert EncryptionManager(str(copy), NEXT).rotate_key(THIRD) == len(ALL)
            assert _opens(copy, THIRD) == list(ALL) and _clean(copy)
        else:
            assert EncryptionManager(str(copy), GOOD).rotate_key(NEXT) == len(ALL)
            assert _opens(copy, NEXT) == list(ALL) and _clean(copy)
    assert moment > 40 and ended_by_a_start > 10
    assert _opens(copy, NEXT) == list(ALL) and _clean(copy)


@needs_fork
def test_a_start_that_ends_a_rotation_can_stop_at_any_moment_too(ws: Path, tmp_path: Path) -> None:
    half = tmp_path / "half"
    for at in range(1, 400):
        shutil.rmtree(half, ignore_errors=True)
        shutil.copytree(ws, half)
        forget(half)
        assert stops_at(lambda: EncryptionManager(str(half), GOOD).rotate_key(NEXT), at), "no stop left files under both keys"
        if 0 < sum((half / rel).read_bytes() != (ws / rel).read_bytes() for rel in ALL) < len(ALL):
            break
    copy, moment = tmp_path / "copy", 0
    while True:
        moment += 1
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(half, copy)
        forget(copy)
        if not stops_at(lambda: EncryptionManager(str(copy), NEXT), moment):
            break
        for lock in copy.rglob("*.lock"):
            if not lock.read_bytes():
                os.utime(lock, (1, 1))
        assert _opens(copy, NEXT) == list(ALL), f"moment {moment}"
    assert moment > 10


def test_a_full_disk_at_any_change_loses_nothing(ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy, at, stopped = tmp_path / "copy", 0, 0
    while True:
        at += 1
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(ws, copy)
        forget(copy)
        manager = EncryptionManager(str(copy), GOOD)
        with monkeypatch.context() as patch:
            seen = full_disk_at(patch, at)
            try:
                manager.rotate_key(NEXT, _paths(copy))
            except (OSError, RuntimeError) as exc:
                stopped += isinstance(exc, key_rotation.RotationStopped)
            else:
                if seen[0] < at:
                    break  # else the refused changes were ones that a rotation can go on without
        assert [manager.decrypt_file(p) for p in _paths(copy)] == [text(rel, "first") for rel in ALL], f"change {at}: this manager"
        assert set(_opens(copy, GOOD)) | set(_opens(copy, NEXT)) == set(ALL), f"change {at}"
    assert at > 10 and stopped > 1


def test_an_error_at_the_second_swap_loses_nothing(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real, swaps = key_rotation.replace_file, []

    def refuses(src: str, dst: str) -> None:
        swaps.append(dst)
        if len(swaps) == 2:
            raise OSError(28, "No space left on device")
        real(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(key_rotation, "replace_file", refuses)
        with pytest.raises(key_rotation.RotationStopped, match="No file is lost"):
            EncryptionManager(str(ws), GOOD).rotate_key(NEXT, _paths(ws))
    left = _opens(ws, GOOD)
    assert len(left) == len(ALL) - 1
    closed = next(rel for rel in ALL if rel not in left)
    with pytest.raises(ValueError, match="new passphrase, which ends the rotation"):
        EncryptionManager(str(ws), GOOD).decrypt_file(str(ws / closed))
    with pytest.raises(RuntimeError, match="another new passphrase"):
        EncryptionManager(str(ws), GOOD).rotate_key(THIRD)
    assert _opens(ws, NEXT) == list(ALL) and _clean(ws)


def test_a_file_that_nobody_named_stops_the_rotation_before_it_writes(ws: Path) -> None:
    before = {p: p.read_bytes() for p in ws.rglob("*") if p.is_file() and p.suffix != ".lock"}
    with pytest.raises(RuntimeError, match="archive-2025.md"):
        EncryptionManager(str(ws), GOOD).rotate_key(NEXT, [str(ws / rel) for rel in SEALED])
    assert {p: p.read_bytes() for p in ws.rglob("*") if p.is_file() and p.suffix != ".lock"} == before
    assert _opens(ws, GOOD) == list(ALL)


def test_with_no_list_the_rotation_finds_the_files(ws: Path) -> None:
    snapshot = ws / "intelligence" / "applied" / "one" / "decisions" / "DECISIONS.md"
    snapshot.parent.mkdir(parents=True)
    shutil.copy2(ws / SEALED[0], snapshot)
    assert EncryptionManager(str(ws), GOOD).rotate_key(NEXT) == len(ALL) + 1
    assert _opens(ws, NEXT) == list(ALL)
    assert EncryptionManager(str(ws), NEXT).decrypt_file(str(snapshot)) == text(SEALED[0], "first")


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads every folder")
def test_a_folder_that_cannot_be_read_stops_the_rotation(ws: Path) -> None:
    shut = ws / "entities"
    shut.mkdir()
    shut.chmod(0)
    try:
        with pytest.raises(RuntimeError, match="entities"):
            EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    finally:
        shut.chmod(0o755)
    assert _opens(ws, GOOD) == list(ALL)


def test_a_workspace_inside_this_one_keeps_its_own_keys(ws: Path) -> None:
    inner = make(ws / "memory" / "other", "inner")
    EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    assert EncryptionManager(str(inner), GOOD).decrypt_file(str(inner / SEALED[0])) == text(SEALED[0], "inner")


def test_a_file_outside_is_not_forgotten_by_the_start_that_ends_the_rotation(ws: Path, tmp_path: Path, monkeypatch) -> None:
    outside = tmp_path / "elsewhere.md"
    shutil.copy2(ws / SEALED[0], outside)
    with monkeypatch.context() as patch:
        patch.setattr(key_rotation, "replace_file", lambda src, dst: (_ for _ in ()).throw(OSError(5, "Input/output error")))
        patch.setattr(key_rotation, "_all_old", lambda paths, pending: False)  # as after a kill
        with pytest.raises(key_rotation.RotationStopped):
            EncryptionManager(str(ws), GOOD).rotate_key(NEXT, [*_paths(ws), str(outside)])
    outside.rename(tmp_path / "away.md")
    manager = EncryptionManager(str(ws), NEXT)  # cannot end it: a file is missing
    assert (ws / KEYS / "salt.next").exists() and _opens(ws, NEXT) == list(ALL)
    manager.encrypt_file(str(ws / "memory" / "2026-01-01.md"))  # and it writes: the keys of the new passphrase
    (tmp_path / "away.md").rename(outside)
    manager = EncryptionManager(str(ws), NEXT)
    assert _clean(ws) and manager.decrypt_file(str(outside)) == text(SEALED[0], "first")
    assert manager.decrypt_file(str(ws / "memory" / "2026-01-01.md")) == text("memory/2026-01-01.md", "first")


def test_a_backup_of_a_stopped_rotation_restores_with_the_new_passphrase(ws: Path, tmp_path: Path, monkeypatch) -> None:
    real, swaps = key_rotation.replace_file, []

    def one_only(src: str, dst: str) -> None:
        swaps.append(dst)
        if len(swaps) == 2:
            raise OSError(28, "No space left on device")
        real(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(key_rotation, "replace_file", one_only)
        with pytest.raises(key_rotation.RotationStopped):
            EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    archive = backup(ws)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", NEXT)
    new = tmp_path / "new"
    restore_workspace(str(new), archive)
    assert (new / KEYS / "salt.next").exists(), "a start inside of the restore, before its files are there, ends no rotation"
    assert _opens(new, NEXT) == list(ALL) and _clean(new)


def test_a_plain_file_that_is_written_during_the_rotation_keeps_that_write(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plain = ws / "memory" / "2026-01-01.md"
    real = key_rotation._replace_all

    def after_a_write(*args) -> None:
        plain.write_bytes(b"written meanwhile\n")
        real(*args)

    monkeypatch.setattr(key_rotation, "_replace_all", after_a_write)
    manager = EncryptionManager(str(ws), GOOD)
    manager.rotate_key(NEXT, [*_paths(ws), str(plain)])
    assert has_magic(plain.read_bytes()) and manager.decrypt_file(str(plain)) == b"written meanwhile\n"


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes and links")
def test_a_new_seal_keeps_the_mode_and_follows_no_planted_link(ws: Path, tmp_path: Path) -> None:
    target, victim = ws / SEALED[0], tmp_path / "victim"
    target.chmod(0o640)
    victim.write_text("outside", encoding="utf-8")
    os.symlink(victim, f"{target}.rotate.tmp")
    EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    assert victim.read_text(encoding="utf-8") == "outside" and target.stat().st_mode & 0o777 == 0o640


def test_blanks_at_the_ends_of_the_new_passphrase_are_refused(ws: Path) -> None:
    with pytest.raises(ValueError, match="spaces at its ends"):
        EncryptionManager(str(ws), GOOD).rotate_key(f" {NEXT}", _paths(ws))
    assert _opens(ws, GOOD) == list(ALL)


def test_a_manager_from_before_the_rotation_seals_nothing_after_it(ws: Path) -> None:
    from mind_mem.storage.refusal import StoreRefused

    late, plain = EncryptionManager(str(ws), GOOD), ws / "memory" / "2026-01-01.md"
    EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    with pytest.raises(StoreRefused) as refused:
        late.encrypt_file(str(plain))
    assert refused.value.cause == "keys_changed" and not has_magic(plain.read_bytes())


def test_a_start_with_no_stopped_rotation_derives_one_key_and_takes_no_lock(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    derived, real = [], encryption._pbkdf2
    monkeypatch.setattr(encryption, "_pbkdf2", lambda *args: derived.append(1) or real(*args))
    monkeypatch.setattr(key_guard, "FileLock", None)
    EncryptionManager(str(ws), GOOD)
    assert derived == [1]


# -- a sealed file that the walk does not meet ---------------------------------------------------------------------------------

not_root = pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads every folder")


def _files(ws: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in ws.rglob("*") if p.is_file() and p.suffix != ".lock"}


@not_root
def test_a_folder_whose_files_cannot_be_reached_stops_the_rotation(ws: Path) -> None:
    before, shut = _files(ws), ws / Path(SEALED[1]).parent
    shut.chmod(0o644)  # its names can be listed, and its files cannot be opened
    try:
        with pytest.raises(RuntimeError, match=Path(SEALED[1]).name):
            EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    finally:
        shut.chmod(0o755)
    assert _files(ws) == before and _opens(ws, GOOD) == list(ALL)


@pytest.mark.parametrize("salt", ["another salt", "the salt of the workspace"])
@pytest.mark.parametrize("listed", ["with the list", "with no list"])
def test_a_key_folder_above_a_sealed_file_stops_the_rotation(ws: Path, salt: str, listed: str) -> None:
    keys = ws / Path(SEALED[1]).parent / KEYS
    keys.mkdir()
    (keys / "salt").write_bytes(bytes(32) if salt == "another salt" else (ws / KEYS / "salt").read_bytes())
    manager = EncryptionManager(str(ws), GOOD)
    if listed == "with no list":
        shutil.rmtree(ws / ".mind-mem-sealed")
        forget(ws)
        manager = EncryptionManager(str(ws), GOOD, accept=True)
    before = _files(ws)
    with pytest.raises(RuntimeError, match=f"{SEALED[1]}.*{KEYS} away"):
        manager.rotate_key(NEXT)
    assert _files(ws) == before
    shutil.rmtree(keys)
    EncryptionManager(str(ws), GOOD, accept=True).accept_files()
    assert _opens(ws, GOOD) == list(ALL)


def test_the_salt_in_a_namespace_folder_makes_it_no_copy(ws: Path) -> None:
    """With no list the salt is all that a look has: the store reads these files with the keys of the workspace."""
    first = EncryptionManager(str(ws), GOOD)
    for rel in ALL:  # the form of 5.0.6: a record with no path
        (ws / rel).write_bytes(encryption._seal_with(first._pair, first._open((ws / rel).read_bytes())[0]))
    (ws / "shared" / "decisions").mkdir(parents=True)
    shutil.copy2(ws / SEALED[0], ws / "shared" / "decisions" / "DECISIONS.md")
    shutil.rmtree(ws / ".mind-mem-sealed", ignore_errors=True)
    forget(ws)
    (ws / "memory" / "bad.md").write_bytes(b"MMENC1" + bytes(80))  # no list is made for it
    manager = EncryptionManager(str(ws), GOOD)
    (ws / "memory" / "bad.md").unlink()
    (ws / "shared" / KEYS).mkdir()
    shutil.copy2(ws / KEYS / "salt", ws / "shared" / KEYS / "salt")
    with pytest.raises(RuntimeError, match="move shared/.mind-mem-keys away"):
        manager.rotate_key(NEXT)
    assert _opens(ws, GOOD) == list(ALL)


def test_a_copy_of_the_workspace_inside_it_keeps_its_keys_and_stops_nothing(ws: Path, tmp_path: Path) -> None:
    shutil.copytree(ws, tmp_path / "copy")
    inner = shutil.move(str(tmp_path / "copy"), str(ws / "memory" / "copy"))
    EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    assert _opens(ws, NEXT) == list(ALL) and _opens(Path(inner), GOOD) == list(ALL)


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_a_salt_that_a_group_reads_stays_readable_for_it(ws: Path) -> None:
    (ws / KEYS / "salt").chmod(0o640)
    EncryptionManager(str(ws), GOOD).rotate_key(NEXT)
    assert (ws / KEYS / "salt").stat().st_mode & 0o777 == 0o640 and _opens(ws, NEXT) == list(ALL)

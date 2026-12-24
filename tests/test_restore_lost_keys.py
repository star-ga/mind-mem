# Copyright 2026 STARGA, Inc.
"""A lost key folder comes back from the backup, and no start puts a new salt in its place.

The command started a store before it read the archive. That start made a new salt, so the keys of the backup looked like
those of another workspace, and ``--force`` moved the files into a folder whose keys did not open them.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from _sealed_ws import FILES, GOOD, KEYS, NEXT, SEALED, backup, make, other_keys, read, text, tree

from mind_mem import backup_restore, block_store_encrypted
from mind_mem.archive_members import ArchiveRefused
from mind_mem.aside import ASIDE_DIR
from mind_mem.backup_restore import restore_workspace
from mind_mem.encryption import _KMS_MASTER_ENV, EncryptionManager
from mind_mem.storage.refusal import StoreRefused


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    return make(tmp_path / "ws", "first")


def _command(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["mind-mem-backup", *argv])
    try:
        backup_restore.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def _newer(ws: Path) -> None:
    (ws / SEALED[1]).unlink()
    (ws / SEALED[1]).write_bytes(text(SEALED[1], "newer"))
    EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / SEALED[1]))


@pytest.mark.parametrize("force", [False, True])
def test_the_command_puts_a_lost_key_folder_back(ws: Path, monkeypatch, capsys, force: bool) -> None:
    archive = backup(ws)
    _newer(ws)
    salt = (ws / KEYS / "salt").read_bytes()
    shutil.rmtree(ws / KEYS)
    assert _command(monkeypatch, "restore", str(ws), "--input", archive, *(["--force"] if force else [])) == 0, capsys.readouterr().err
    assert (ws / KEYS / "salt").read_bytes() == salt and not (ws / ASIDE_DIR).exists()
    assert read(ws, SEALED[0]) == text(SEALED[0], "first")
    assert read(ws, SEALED[1]) == text(SEALED[1], "first" if force else "newer")


@pytest.mark.parametrize("salt", [os.urandom(32), b"cut"], ids=["a-new-salt", "a-damaged-one"])
def test_a_wrong_salt_in_its_place_gives_way_to_the_right_one(ws: Path, monkeypatch, capsys, salt: bytes) -> None:
    """What the start of 5.0.4 left behind. The salt that opens nothing is kept aside, and no file moves."""
    archive, right = backup(ws), (ws / KEYS / "salt").read_bytes()
    _newer(ws)
    (ws / KEYS / "salt").write_bytes(salt)
    assert _command(monkeypatch, "restore", str(ws), "--input", archive) == 0, capsys.readouterr().err
    assert (ws / KEYS / "salt").read_bytes() == right and read(ws, SEALED[1]) == text(SEALED[1], "newer")
    kept = [p for p in (ws / ASIDE_DIR).rglob("*") if p.is_file()]
    assert {p.name for p in kept} == {"salt", "salt.check"}, "a file moved"
    assert [p.read_bytes() for p in kept if p.name == "salt"] == [salt]


@pytest.mark.parametrize("force", [False, True])
def test_the_keys_of_another_workspace_are_not_taken_for_the_lost_ones(ws: Path, tmp_path: Path, force: bool) -> None:
    archive = backup(make(tmp_path / "other", "other"))
    sealed = (ws / SEALED[0]).read_bytes()
    shutil.rmtree(ws / KEYS)
    if not force:
        before = tree(ws)
        with pytest.raises(ArchiveRefused, match="other keys than this workspace"):
            restore_workspace(str(ws), archive)
        assert tree(ws) == before and not (ws / KEYS).exists()
        return
    got = restore_workspace(str(ws), archive, force=True)
    assert read(ws, SEALED[0]) == text(SEALED[0], "other")
    assert (Path(got["moved_aside"]) / SEALED[0]).read_bytes() == sealed


def test_a_salt_that_the_passphrase_at_hand_does_not_fit_is_no_lost_salt(ws: Path) -> None:
    """The files were sealed again under a new passphrase and the old one is set: nothing opens them, and their salt is theirs."""
    archive = backup(ws)
    EncryptionManager(str(ws), GOOD).rotate_key(NEXT, [str(ws / rel) for rel in SEALED])
    salt = (ws / KEYS / "salt").read_bytes()
    with pytest.raises(ArchiveRefused, match="other keys than this workspace"):
        restore_workspace(str(ws), archive)
    assert (ws / KEYS / "salt").read_bytes() == salt
    aside = Path(restore_workspace(str(ws), archive, force=True)["moved_aside"])
    assert [read(aside, rel, NEXT) for rel in SEALED] == [text(rel, "first") for rel in SEALED]


def test_a_sealed_file_outside_of_the_backed_up_folders_moves_with_its_keys(ws: Path) -> None:
    archive = backup(ws)
    other_keys(ws)
    (ws / "handbook.md").write_bytes(b"# by hand\n")
    EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / "handbook.md"))
    aside = Path(restore_workspace(str(ws), archive, force=True)["moved_aside"])
    assert read(aside, "handbook.md") == b"# by hand\n" and not (ws / "handbook.md").exists()


@pytest.mark.parametrize("gone", ["folder", "salt"])
def test_no_start_makes_a_new_salt_over_a_sealed_file(ws: Path, gone: str) -> None:
    if gone == "folder":
        shutil.rmtree(ws / KEYS)
    else:
        (ws / KEYS / "salt").unlink()
    before = tree(ws)
    for start in (lambda: EncryptionManager(str(ws), GOOD), lambda: block_store_encrypted.get_block_store(str(ws))):
        with pytest.raises((ValueError, StoreRefused)) as said:
            start()
        assert KEYS in str(said.value) and "mind-mem-backup restore" in str(said.value)
    assert tree(ws) == before and (ws / KEYS).exists() is (gone == "salt")


def test_what_moved_aside_does_not_count_as_a_sealed_file_of_the_workspace(ws: Path) -> None:
    """It has its own keys. A workspace whose files are all aside may start with a new salt."""
    (ws / ASIDE_DIR).mkdir()
    for rel in (KEYS, *{rel.split("/")[0] for rel in FILES}):
        shutil.move(str(ws / rel), str(ws / ASIDE_DIR / rel))
    EncryptionManager(str(ws), GOOD)
    assert (ws / KEYS / "salt").is_file()


@pytest.mark.parametrize("archive", ["not there", "no archive"])
def test_with_no_archive_to_read_the_command_says_so(ws: Path, tmp_path: Path, monkeypatch, capsys, archive: str) -> None:
    path = tmp_path / "b.tar.gz"
    if archive == "no archive":
        path.write_bytes(b"hello")
    before = tree(ws)
    assert _command(monkeypatch, "restore", str(ws), "--input", str(path)) == 1
    said = capsys.readouterr().err
    assert "nothing was written" in said and str(path) in said and "Traceback" not in said and tree(ws) == before


@pytest.mark.parametrize("force", [False, True])
def test_a_failed_start_refuses_a_plain_archive_before_the_first_write(ws: Path, tmp_path: Path, monkeypatch, force: bool) -> None:
    archive = backup(make(tmp_path / "plain", "other", sealed=False))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "short")
    before = tree(ws)
    with pytest.raises(StoreRefused):
        restore_workspace(str(ws), archive, force=force)
    assert tree(ws) == before


def test_a_damaged_file_of_the_workspace_goes_aside_and_is_named(ws: Path) -> None:
    """The restore is the repair of a damaged file, so that file never stops it and is never written over without a copy."""
    archive = backup(ws)
    broken = (ws / SEALED[0]).read_bytes()[:-1] + b"?"
    (ws / SEALED[0]).write_bytes(broken)
    got = restore_workspace(str(ws), archive, force=True)
    assert got["closed_here"] == [SEALED[0]] and read(ws, SEALED[0]) == text(SEALED[0], "first")
    assert (Path(got["moved_aside"]) / SEALED[0]).read_bytes() == broken


@pytest.mark.parametrize("force", [False, True])
def test_a_damaged_file_beside_a_lost_key_folder_is_named_and_kept(ws: Path, force: bool) -> None:
    archive = backup(ws)
    broken = (ws / SEALED[0]).read_bytes()[:-1] + b"?"
    (ws / SEALED[0]).write_bytes(broken)
    shutil.rmtree(ws / KEYS)
    got = restore_workspace(str(ws), archive, force=force)
    assert got["closed_here"] == [SEALED[0]] and read(ws, SEALED[1]) == text(SEALED[1], "first")
    kept = Path(got["moved_aside"]) / SEALED[0] if force else ws / SEALED[0]
    assert kept.read_bytes() == broken


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("beside", ["salt.previous", "the data key", "both"])
def test_a_lost_salt_comes_back_beside_another_key_record(ws: Path, monkeypatch, capsys, beside: str, force: bool) -> None:
    """The record that is left opens every file, so nothing looked lost, and still no store starts."""
    if beside != "salt.previous":
        pytest.importorskip("cryptography")
        monkeypatch.setenv(_KMS_MASTER_ENV, base64.b64encode(b"K" * 32).decode())
        (ws / "mind-mem.json").write_text(json.dumps({"v4": {"tenant_kms": {"enabled": True}}}), encoding="utf-8")
        for rel in SEALED:
            (ws / rel).write_bytes(text(rel, "first"))
            EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / rel))
    archive, salt = backup(ws), (ws / KEYS / "salt").read_bytes()
    _newer(ws)
    if beside != "the data key":
        (ws / KEYS / "salt.previous").write_bytes(salt)
    (ws / KEYS / "salt").unlink()
    kept = {p.name: p.read_bytes() for p in (ws / KEYS).iterdir()}
    assert _command(monkeypatch, "restore", str(ws), "--input", archive, *(["--force"] if force else [])) == 0, capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in (ws / KEYS).iterdir()} == {**kept, "salt": salt} and not (ws / ASIDE_DIR).exists()
    assert read(ws, SEALED[1]) == text(SEALED[1], "first" if force else "newer")


@pytest.mark.parametrize("left", ["nothing", "a retained salt"])
def test_a_lost_salt_never_comes_from_the_archive_of_another_workspace(ws: Path, tmp_path: Path, left: str) -> None:
    archive = backup(make(tmp_path / "other", "other"))
    salt = (ws / KEYS / "salt").read_bytes()
    (ws / KEYS / "salt").rename(ws / KEYS / ("salt.previous" if left != "nothing" else "salt.lost"))
    before = tree(ws)
    with pytest.raises(ArchiveRefused, match="other keys than this workspace"):
        restore_workspace(str(ws), archive)
    assert tree(ws) == before
    if left != "nothing":
        aside = Path(restore_workspace(str(ws), archive, force=True)["moved_aside"])
        assert (aside / KEYS / "salt.previous").read_bytes() == salt and read(ws, SEALED[0]) == text(SEALED[0], "other")


def test_a_retained_salt_keeps_the_files_open_that_only_it_opens(ws: Path) -> None:
    """A rotation stopped half way and then the new salt was lost. The backup is from after the rotation of the first file."""
    manager = EncryptionManager(str(ws), GOOD)
    first = (ws / SEALED[0]).read_bytes()
    old = manager._salt
    other_keys(ws)
    archive, salt = backup(ws), (ws / KEYS / "salt").read_bytes()
    (ws / SEALED[0]).write_bytes(first)  # still under the old salt
    (ws / KEYS / "salt.previous").write_bytes(old)
    (ws / KEYS / "salt").unlink()
    got = restore_workspace(str(ws), archive)
    assert got["closed_here"] == [] and got["moved_aside"] is None
    assert (ws / KEYS / "salt").read_bytes() == salt and [read(ws, rel) for rel in SEALED] == [text(rel, "first") for rel in SEALED]


def test_a_linked_key_folder_with_no_salt_is_never_written_through(ws: Path, tmp_path: Path) -> None:
    archive, there = backup(ws), tmp_path / "keys"
    (ws / KEYS / "salt").rename(ws / KEYS / "salt.previous")
    shutil.move(str(ws / KEYS), str(there))
    (ws / KEYS).symlink_to(there, target_is_directory=True)
    before = tree(there)
    with pytest.raises(ArchiveRefused, match="copy .mind-mem-keys/salt from the archive"):
        restore_workspace(str(ws), archive)
    assert tree(there) == before


def test_the_salt_that_comes_back_brings_its_check_value(ws: Path) -> None:
    """The check value that is left names the lost salt of a rotation, so each write under the older salt was refused."""
    archive, old = backup(ws), (ws / KEYS / "salt").read_bytes()
    first = {rel: (ws / rel).read_bytes() for rel in SEALED}
    other_keys(ws)
    for rel in SEALED:
        (ws / rel).write_bytes(first[rel])
    (ws / KEYS / "salt.previous").write_bytes(old)
    (ws / KEYS / "salt").unlink()
    restore_workspace(str(ws), archive)
    assert (ws / KEYS / "salt.check").read_bytes().startswith(old)
    _newer(ws)
    assert read(ws, SEALED[1]) == text(SEALED[1], "newer")

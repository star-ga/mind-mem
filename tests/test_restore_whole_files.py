# Copyright 2026 STARGA, Inc.
"""A backup or a restore that stops leaves each file whole, and says where the files are.

A failed backup removed the older archive of its name. A restore wrote each file in place, so a full disk left half of
one, and once a cut ``mind-mem.json``. An error after the present files moved aside did not name their folder.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

import pytest
from _sealed_ws import FILES, GOOD, KEYS, SEALED, backup, extra, make, other_keys, read, text, tree

from mind_mem import backup_keys, backup_restore, restore_files
from mind_mem.archive_members import ArchiveRefused
from mind_mem.aside import ASIDE_DIR
from mind_mem.backup_restore import backup_workspace, restore_workspace
from mind_mem.encryption import EncryptionManager
from mind_mem.restore_files import RestoreStopped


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


def _full_after(monkeypatch, files: int) -> None:
    """The disk is full in the middle of the write after *files* whole ones."""
    real, seen = shutil.copyfileobj, []

    def copy(source, target, *rest) -> None:
        seen.append(1)
        if len(seen) > files:
            target.write(source.read(7))
            raise OSError(28, "No space left on device")
        real(source, target, *rest)

    monkeypatch.setattr(restore_files.shutil, "copyfileobj", copy)


@pytest.mark.parametrize("why", ["rotation", "a full disk", "nothing to back up"])
def test_a_failed_backup_leaves_the_older_archive_of_its_name(ws: Path, tmp_path: Path, monkeypatch, why: str) -> None:
    archive = Path(backup(ws))
    older = archive.read_bytes()
    source = ws
    if why == "nothing to back up":
        source = tmp_path / "empty"
        source.mkdir()
    else:
        real = backup_keys.KeyRecorder.saw

        def saw(self, info):
            if why == "a full disk" and info.name == SEALED[1]:
                raise OSError(28, "No space left on device")
            if info.name == SEALED[1]:
                other_keys(ws)
            return real(self, info)

        monkeypatch.setattr(backup_keys.KeyRecorder, "saw", saw)
    with pytest.raises((ValueError, OSError)):
        backup_workspace(str(source), str(archive))
    assert archive.read_bytes() == older and [p.name for p in tmp_path.iterdir() if p.is_file()] == [archive.name]


def test_a_backup_inside_the_workspace_holds_neither_itself_nor_the_older_one(ws: Path) -> None:
    for _ in range(2):
        archive = backup_workspace(str(ws), str(ws / "memory" / "b.tar.gz"))
        with tarfile.open(archive) as tar:
            assert not [name for name in tar.getnames() if name.endswith((".gz", ".tmp"))]


@pytest.mark.skipif(sys.platform == "win32", reason="no modes there")
@pytest.mark.parametrize("sealed", [True, False])
def test_only_an_archive_with_keys_is_for_its_owner_alone(tmp_path: Path, monkeypatch, sealed: bool) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    (tmp_path / "plain").write_bytes(b"")
    archive = backup(make(tmp_path / "ws", "first", sealed=sealed))
    assert os.stat(archive).st_mode & 0o777 == (0o600 if sealed else os.stat(tmp_path / "plain").st_mode & 0o777)


def test_the_backup_names_the_sealed_files_that_it_does_not_hold(ws: Path, monkeypatch, capsys) -> None:
    manager = EncryptionManager(str(ws), GOOD)
    for rel in ("handbook.md", "maintenance/tracked/notes.md", ".mind-mem-aside/restore-20260101-000000/a.md"):
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_bytes(b"# by hand\n")
        manager.encrypt_file(str(ws / rel))
    (ws / "plain.md").write_bytes(b"# plain\n")
    assert _command(monkeypatch, "backup", str(ws), "--output", str(ws.parent / "b.tar.gz")) == 0
    said = capsys.readouterr().err
    assert "3 sealed file(s)" in said and ".mind-mem-aside/, handbook.md, maintenance/tracked/notes.md" in said and "plain.md" not in said


@pytest.mark.parametrize("files", [0, 1, 2])
def test_a_full_disk_leaves_no_half_of_a_file(ws: Path, monkeypatch, files: int) -> None:
    archive, before = backup(ws), tree(ws)
    for rel in FILES[2:]:
        (ws / rel).write_bytes(b"# a later day\n")
    live = tree(ws)
    _full_after(monkeypatch, files)
    with pytest.raises(OSError, match="No space"):
        restore_workspace(str(ws), archive, force=True)
    now = tree(ws)
    assert now.keys() == live.keys() and all(now[rel] in (before[rel], live[rel]) for rel in now)


def test_the_live_config_is_never_out_of_its_place(ws: Path, monkeypatch) -> None:
    """The archive's copy was written over it and the live one put back at the end: a stop between left the other one."""
    archive = backup(ws)
    live = json.dumps({"mine": True})
    (ws / "mind-mem.json").write_text(live, encoding="utf-8")
    seen: list[str] = []
    real = restore_files.write_file
    monkeypatch.setattr(
        backup_restore, "write_file", lambda *args: (real(*args), seen.append((ws / "mind-mem.json").read_text(encoding="utf-8")))
    )
    restore_workspace(str(ws), archive, force=True)
    assert seen and set(seen) == {live} and (ws / "mind-mem.json").read_text(encoding="utf-8") == live


@pytest.mark.skipif(sys.platform == "win32", reason="no modes there")
def test_a_file_keeps_the_mode_it_had(ws: Path) -> None:
    archive = backup(ws)
    os.chmod(ws / FILES[2], 0o700)
    restore_workspace(str(ws), archive, force=True)
    assert os.stat(ws / FILES[2]).st_mode & 0o777 == 0o700


def test_a_stop_after_the_move_names_the_folder(ws: Path, monkeypatch, capsys) -> None:
    archive = backup(ws)
    other_keys(ws)
    with monkeypatch.context() as full:
        _full_after(full, 1)
        with pytest.raises(RestoreStopped, match="No space left"):
            restore_workspace(str(ws), archive, force=True)
    aside = next((ws / ASIDE_DIR).iterdir())
    assert [read(aside, rel) for rel in SEALED] == [text(rel, "first") for rel in SEALED]
    other_keys(make(ws.parent / "again", "own"))
    with monkeypatch.context() as full:
        _full_after(full, 1)
        assert _command(full, "restore", str(ws.parent / "again"), "--input", archive, "--force") == 1
    said = capsys.readouterr().err
    assert "Restore stopped" in said and str(ws.parent / "again" / ASIDE_DIR) in said and "Traceback" not in said
    restore_workspace(str(ws), archive, force=True)
    assert [read(ws, rel) for rel in SEALED] == [text(rel, "first") for rel in SEALED], "the next restore heals it"


def test_a_linked_key_folder_has_its_own_sentence(ws: Path, tmp_path: Path) -> None:
    archive = backup(make(tmp_path / "other", "other"))
    shared = tmp_path / "shared-keys"
    shutil.move(str(ws / KEYS), str(shared))
    try:
        os.symlink(shared, ws / KEYS, target_is_directory=True)
    except OSError:
        pytest.skip("no links here")
    before, salt = tree(ws), (shared / "salt").read_bytes()
    with pytest.raises(ArchiveRefused, match="is a link to another folder") as said:
        restore_workspace(str(ws), archive, force=True)
    assert "holds no key material" not in str(said.value) and tree(ws) == before and (shared / "salt").read_bytes() == salt


def test_what_was_left_out_is_said(ws: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    archive = extra(backup(ws), tmp_path / "wal.tar.gz", (".mind-mem-wal/x.undo.jsonl", b"{}\n"))
    assert _command(monkeypatch, "restore", str(ws), "--input", archive, "--force") == 0
    assert "Left out" in (out := capsys.readouterr().out) and ".mind-mem-wal/" in out

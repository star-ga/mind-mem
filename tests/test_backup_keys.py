# Copyright 2026 STARGA, Inc.
"""A backup of a sealed workspace can be restored, and a restore never leaves a sealed file that nothing opens.

Up to 5.0.4 the backup left the key folder out. Restored into a new folder no file opened, and a forced restore after a
rotation wrote files that no passphrase opened over files that did; both said how many files they restored.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tarfile
from pathlib import Path

import pytest
from test_sealed_proposal_append import GOOD

from mind_mem import backup_keys, backup_restore
from mind_mem.archive_members import MANIFEST, ArchiveRefused
from mind_mem.aside import ASIDE_DIR
from mind_mem.backup_keys import manifest_of
from mind_mem.backup_restore import backup_workspace, restore_workspace
from mind_mem.encryption import EncryptionManager, has_magic

NEXT = "the-passphrase-after-the-rotation"
FILES = ("decisions/DECISIONS.md", "tasks/TASKS.md", "memory/2026-01-01.md")
SEALED = FILES[:2]


def _text(rel: str, word: str) -> bytes:
    return f"# {rel}\n\n[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: the {word} plank\n".encode()


def _make(root: Path, word: str, *, sealed: bool = True, passphrase: str = GOOD) -> Path:
    for rel in FILES:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(_text(rel, word))
    (root / "mind-mem.json").write_text("{}", encoding="utf-8")
    if sealed:
        manager = EncryptionManager(str(root), passphrase)
        for rel in SEALED:
            manager.encrypt_file(str(root / rel))
    return root


def _read(root: Path, rel: str, passphrase: str = GOOD) -> bytes:
    """What the file holds, opened with the keys of *root*. Raises when it does not open."""
    data = (root / rel).read_bytes()
    return EncryptionManager(str(root), passphrase).decrypt(data) if has_magic(data) else data


def _tree(root: Path) -> dict[str, bytes]:
    """Every file but the locks and the ledgers, which a refusal may touch by starting the store."""
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix != ".lock" and not p.name.startswith(("hash_chain", "evidence_chain"))
    }


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    return _make(tmp_path / "ws", "first")


def _old_archive(new: str, out: Path) -> str:
    """The archive as 5.0.4 wrote it: no key folder and no manifest."""
    with tarfile.open(new) as src, tarfile.open(out, "w:gz") as dst:
        for member in src.getmembers():
            if ".mind-mem-keys" not in member.name and member.name != MANIFEST:
                dst.addfile(member, src.extractfile(member) if member.isfile() else None)
    return str(out)


def _damage(archive: str, out: Path, *names: str) -> str:
    """A copy of *archive* in which the last byte of each of *names* is another one."""
    with tarfile.open(archive) as src, tarfile.open(out, "w:gz") as dst:
        for member in src.getmembers():
            data = src.extractfile(member).read() if member.isfile() else b""
            if member.name in names:
                data = data[:-1] + bytes([data[-1] ^ 1])
            dst.addfile(member, io.BytesIO(data) if member.isfile() else None)
    return str(out)


def test_a_backup_of_a_sealed_workspace_opens_in_a_new_folder(ws: Path, tmp_path: Path) -> None:
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    said = manifest_of(archive)
    assert said["sealed_files"] == 2 and ".mind-mem-keys/salt" in said["key_material"] and "passphrase" in said["note"]
    if sys.platform != "win32":
        assert os.stat(archive).st_mode & 0o077 == 0, "the archive holds key material and others can read it"
    there = tmp_path / "there"
    got = restore_workspace(str(there), archive)
    assert got["moved_aside"] is None and got["left_in_archive"] == []
    for rel in FILES:
        assert _read(there, rel) == _text(rel, "first")
    assert not (there / MANIFEST).exists()
    assert (there / ".mind-mem-keys" / "salt").read_bytes() == (ws / ".mind-mem-keys" / "salt").read_bytes()


def test_a_backup_with_no_sealed_file_is_as_before(tmp_path: Path) -> None:
    root = _make(tmp_path / "plain", "first", sealed=False)
    archive = backup_workspace(str(root), str(tmp_path / "b.tar.gz"))
    with tarfile.open(archive) as tar:
        assert not [n for n in tar.getnames() if "keys" in n or n == MANIFEST]
    assert manifest_of(archive) == {}


def test_a_backup_of_a_rotated_workspace_is_refused_by_the_other_passphrase(ws: Path, tmp_path: Path, monkeypatch) -> None:
    """A forced restore of a backup from before the rotation: with the new passphrase its files open with nothing."""
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    EncryptionManager(str(ws), GOOD).rotate_key(NEXT, [str(ws / rel) for rel in SEALED])
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", NEXT)
    before = _tree(ws)
    for force in (True, False):
        with pytest.raises(ArchiveRefused, match="do not open 2 of its 2"):
            restore_workspace(str(ws), archive, force=force)
    assert _tree(ws) == before
    assert _read(ws, SEALED[0], NEXT) == _text(SEALED[0], "first")


def test_a_forced_restore_with_other_keys_moves_the_present_files_aside(ws: Path, tmp_path: Path) -> None:
    archive = backup_workspace(str(_make(tmp_path / "other", "other")), str(tmp_path / "b.tar.gz"))
    (ws / "entities").mkdir()
    (ws / "entities" / "tools.md").write_bytes(_text("entities/tools.md", "own"))
    EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / "entities" / "tools.md"))
    before = _tree(ws)
    with pytest.raises(ArchiveRefused, match="other keys than this workspace"):
        restore_workspace(str(ws), archive)
    assert _tree(ws) == before
    got = restore_workspace(str(ws), archive, force=True)
    aside = Path(got["moved_aside"])
    assert aside.parent == ws / ASIDE_DIR
    for rel in FILES:
        assert _read(ws, rel) == _text(rel, "other") and _read(aside, rel) == _text(rel, "first")
    assert _read(aside, "entities/tools.md") == _text("entities/tools.md", "own")
    assert not (ws / "entities" / "tools.md").exists(), "a sealed file stayed under keys that do not open it"
    again = restore_workspace(str(ws), archive, force=True)
    assert again["moved_aside"] is None, "the keys are the same now: nothing is moved"


def test_a_folder_that_was_moved_aside_stops_no_rotation_and_is_no_second_key(ws: Path, tmp_path: Path) -> None:
    from mind_mem.doctor_cache import key_folders

    archive = backup_workspace(str(_make(tmp_path / "other", "other")), str(tmp_path / "b.tar.gz"))
    aside = Path(restore_workspace(str(ws), archive, force=True)["moved_aside"])
    held = {path: path.read_bytes() for path in aside.rglob("*") if path.is_file()}
    assert sorted(key_folders(str(ws))) == ["moved_aside"]
    assert EncryptionManager(str(ws), GOOD).rotate_key(NEXT, [str(ws / rel) for rel in SEALED]) == len(SEALED)
    assert _read(ws, SEALED[0], NEXT) == _text(SEALED[0], "other")
    assert {path: path.read_bytes() for path in aside.rglob("*") if path.is_file()} == held
    assert _read(aside, SEALED[0]) == _text(SEALED[0], "first")


def test_a_stop_after_the_present_files_moved_loses_none(ws: Path, tmp_path: Path, monkeypatch) -> None:
    from mind_mem import encryption

    archive = backup_workspace(str(_make(tmp_path / "other", "other")), str(tmp_path / "b.tar.gz"))
    real = encryption._write_key_material

    def stop(path: str, data: bytes) -> None:
        if ASIDE_DIR not in path:
            raise OSError("the power went")
        real(path, data)

    monkeypatch.setattr(encryption, "_write_key_material", stop)
    with pytest.raises(OSError, match="the power went"):
        restore_workspace(str(ws), archive, force=True)
    monkeypatch.undo()
    aside = next((ws / ASIDE_DIR).iterdir())
    for rel in SEALED:
        assert _read(aside, rel) == _text(rel, "first")


def test_an_old_archive_says_that_it_holds_no_keys(ws: Path, tmp_path: Path) -> None:
    old = _old_archive(backup_workspace(str(ws), str(tmp_path / "b.tar.gz")), tmp_path / "old.tar.gz")
    there = tmp_path / "there"
    with pytest.raises(ArchiveRefused, match="holds no key material"):
        restore_workspace(str(there), old)
    assert not there.exists() or not list(there.rglob("*.md"))
    stranger = _make(tmp_path / "stranger", "own")
    before = _tree(stranger)
    with pytest.raises(ArchiveRefused, match="holds no key material"):
        restore_workspace(str(stranger), old, force=True)
    assert _tree(stranger) == before


def test_an_old_archive_goes_back_to_the_workspace_it_came_from(ws: Path, tmp_path: Path) -> None:
    old = _old_archive(backup_workspace(str(ws), str(tmp_path / "b.tar.gz")), tmp_path / "old.tar.gz")
    (ws / SEALED[0]).unlink()
    got = restore_workspace(str(ws), old, force=True)
    assert got["moved_aside"] is None and _read(ws, SEALED[0]) == _text(SEALED[0], "first")


def test_keys_that_open_the_archive_stay_as_they_are(ws: Path, tmp_path: Path) -> None:
    """A rotation that stopped left a second salt beside the first: the restore takes neither away and moves nothing."""
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    keys = ws / ".mind-mem-keys"
    (keys / "salt.previous").write_bytes((keys / "salt").read_bytes())
    got = restore_workspace(str(ws), archive, force=True)
    assert got["moved_aside"] is None and (keys / "salt.previous").exists()


def test_with_no_passphrase_a_sealed_archive_is_not_restored(ws: Path, tmp_path: Path, monkeypatch) -> None:
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    with pytest.raises(ArchiveRefused, match="PASSPHRASE is not set"):
        restore_workspace(str(tmp_path / "there"), archive)
    assert manifest_of(backup_workspace(str(ws), str(tmp_path / "c.tar.gz")))["key_material"], "a backup needs no passphrase"


def test_one_damaged_file_does_not_hold_back_the_others(ws: Path, tmp_path: Path) -> None:
    good = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    archive = _damage(good, tmp_path / "damaged.tar.gz", SEALED[0])
    with pytest.raises(ArchiveRefused, match=f"1 of its 2.*{SEALED[0]}"):
        restore_workspace(str(ws), archive)
    (ws / SEALED[1]).unlink()
    got = restore_workspace(str(ws), archive, force=True)
    assert got["left_in_archive"] == [SEALED[0]]
    assert [_read(ws, rel) for rel in SEALED] == [_text(rel, "first") for rel in SEALED]


def test_a_salt_in_an_archive_with_no_sealed_file_is_never_written(ws: Path, tmp_path: Path) -> None:
    crafted = tmp_path / "crafted.tar.gz"
    with tarfile.open(crafted, "w:gz") as tar:
        for name, data in ((".mind-mem-keys/salt", b"x" * 32), (FILES[2], b"# a day\n")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    restore_workspace(str(ws), str(crafted), force=True)
    assert (ws / FILES[2]).read_bytes() == b"# a day\n" and _read(ws, SEALED[0]) == _text(SEALED[0], "first")


def test_the_present_keys_go_aside_when_nothing_is_sealed_with_them(ws: Path, tmp_path: Path) -> None:
    """A new workspace on the encrypted backend has a salt that no file needs: the restore needs no force."""
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    there = tmp_path / "there"
    there.mkdir()
    EncryptionManager(str(there), GOOD)
    salt = (there / ".mind-mem-keys" / "salt").read_bytes()
    got = restore_workspace(str(there), archive)
    assert _read(there, SEALED[0]) == _text(SEALED[0], "first")
    assert Path(got["moved_aside"], ".mind-mem-keys", "salt").read_bytes() == salt


def test_a_half_done_rotation_is_backed_up_with_both_salts(ws: Path, tmp_path: Path) -> None:
    keys = ws / ".mind-mem-keys"
    (keys / "salt.previous").write_bytes((keys / "salt").read_bytes())
    (keys / "salt").write_bytes(os.urandom(32))
    (ws / FILES[2]).write_bytes(EncryptionManager(str(ws), GOOD).encrypt(_text(FILES[2], "first")))
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    restore_workspace(str(tmp_path / "there"), archive)
    for rel in FILES:
        assert _read(tmp_path / "there", rel) == _text(rel, "first")


def test_a_rotation_during_the_backup_leaves_no_archive(ws: Path, tmp_path: Path, monkeypatch) -> None:
    real = backup_keys.KeyRecorder.saw

    def rotate_then(self, info):
        if info.name == SEALED[1]:
            EncryptionManager(str(ws), GOOD).rotate_key(NEXT, [str(ws / rel) for rel in SEALED])
        return real(self, info)

    monkeypatch.setattr(backup_keys.KeyRecorder, "saw", rotate_then)
    with pytest.raises(ValueError, match="run the backup again"):
        backup_workspace(str(ws), str(tmp_path / "b.tar.gz"))
    assert not (tmp_path / "b.tar.gz").exists()


def _cli(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["mind-mem-backup", *argv])
    try:
        backup_restore.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def test_the_command_says_what_it_did(ws: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    archive = str(tmp_path / "b.tar.gz")
    assert _cli(monkeypatch, "backup", str(ws), "--output", archive) == 0
    assert "2 sealed file(s) and the key folder" in capsys.readouterr().out
    other = _make(tmp_path / "other", "own")
    assert _cli(monkeypatch, "restore", str(other), "--input", archive) == 1
    assert "nothing was written" in capsys.readouterr().err
    assert _cli(monkeypatch, "restore", str(other), "--input", archive, "--force") == 0
    assert ASIDE_DIR in capsys.readouterr().out
    damaged = _damage(archive, tmp_path / "d.tar.gz", SEALED[0])
    assert _cli(monkeypatch, "restore", str(other), "--input", damaged, "--force") == 0
    assert SEALED[0] in capsys.readouterr().err


def test_a_backup_with_no_key_folder_warns(ws: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    import shutil

    shutil.rmtree(ws / ".mind-mem-keys")
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    assert _cli(monkeypatch, "backup", str(ws), "--output", str(tmp_path / "b.tar.gz")) == 0
    assert "no key folder" in capsys.readouterr().err
    with tarfile.open(tmp_path / "b.tar.gz") as tar:
        assert json.load(tar.extractfile(MANIFEST))["key_material"] == []

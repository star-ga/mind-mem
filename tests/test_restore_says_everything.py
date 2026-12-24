# Copyright 2026 STARGA, Inc.
"""A backup and a restore leave no file behind without a word, and a stop in the middle does not stop the next one."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest
from _sealed_ws import FILES, GOOD, KEYS, backup, fewer_rounds, make, repack, text

from mind_mem import backup_restore, backup_temp
from mind_mem.archive_members import ArchiveRefused
from mind_mem.backup_restore import restore_workspace
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.storage import get_block_store

LEFT = ".restore-0123456789abcdef.tmp"
PLAIN = "decisions/DECISIONS.md"


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fewer_rounds(monkeypatch)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE_FILE", raising=False)
    return make(tmp_path / "ws", "first")


def _command(monkeypatch, capsys, *args: str) -> tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", ["backup_restore", *args])
    try:
        backup_restore.main()
        code = 0
    except SystemExit as exc:
        code = int(exc.code or 0)
    said = capsys.readouterr()
    return code, said.out, said.err


def _names(archive: str) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(archive) as tar:
        return {member.name: member for member in tar.getmembers()}


# --- a second name of a file ------------------------------------------------


@pytest.mark.parametrize("sealed", [False, True])
def test_two_names_of_one_file_are_both_in_the_backup(ws: Path, tmp_path: Path, sealed: bool) -> None:
    first, second = ws / "entities" / "h1.md", ws / "entities" / "h2.md"
    first.parent.mkdir(exist_ok=True)
    first.write_text("[N-1]\nStatement: one text under two names\n", encoding="utf-8")
    if sealed:
        encrypt_workspace(str(ws))
    os.link(first, second)
    archive = backup(ws)
    assert not [name for name, member in _names(archive).items() if member.islnk()]
    result = restore_workspace(str(tmp_path / "new"), archive)
    assert result["blocked"] == 0
    for path in (first, second):
        assert (tmp_path / "new" / "entities" / path.name).read_bytes() == first.read_bytes()


def test_a_member_that_is_a_link_is_named(ws: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    """An archive of an older version holds the second name of a file as a link."""
    archive = str(tmp_path / "old.tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(ws / "MEMORY.md" if (ws / "MEMORY.md").exists() else ws / PLAIN, arcname="entities/h1.md")
        info = tarfile.TarInfo("entities/h2.md")
        info.type, info.linkname = tarfile.LNKTYPE, "entities/h1.md"
        tar.addfile(info)
        for name in os.listdir(ws / KEYS):
            if not name.endswith(".lock"):
                tar.add(ws / KEYS / name, arcname=f"{KEYS}/{name}")
    code, _out, err = _command(monkeypatch, capsys, "restore", str(tmp_path / "new"), "-i", archive)
    assert code == 0 and "entities/h2.md" in err and "stay in the archive" in err


def test_an_archive_that_writes_no_file_fails(ws: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    archive = str(tmp_path / "absolute.tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("/decisions/DECISIONS.md")
        tar.addfile(info)
    code, _out, err = _command(monkeypatch, capsys, "restore", str(tmp_path / "new"), "-i", archive)
    assert code == 1 and "no file to write" in err and "/decisions/DECISIONS.md" in err


# --- what a stop leaves -----------------------------------------------------


def test_what_a_killed_restore_left_is_in_no_backup_and_goes(ws: Path) -> None:
    for folder in ("", "decisions", "memory"):
        (ws / folder / LEFT).write_bytes(b"half")
    mine = ws / "decisions" / ".restore-mine.tmp"
    mine.write_bytes(b"a file of the user")
    archive = backup(ws)
    assert not [name for name in _names(archive) if name.endswith(LEFT)]
    restore_workspace(str(ws), archive, force=True)
    assert not list(ws.rglob(LEFT)) and mine.read_bytes() == b"a file of the user"


def test_an_archive_that_packed_such_a_file_does_not_bring_it_back(ws: Path, tmp_path: Path) -> None:
    archive = repack(backup(ws), tmp_path / "old.tar.gz", lambda name: f"decisions/{LEFT}" if name == PLAIN else name)
    restore_workspace(str(tmp_path / "new"), archive)
    assert not list((tmp_path / "new").rglob("*.tmp"))


def test_a_backup_takes_away_what_a_killed_one_left_and_nothing_else(ws: Path) -> None:
    dead, alive = (ws.parent / f".backup-{sign * 16}.tmp" for sign in "ab")
    for path in (dead, alive):
        path.write_bytes(b"half")
    old = time.time() - 2 * backup_temp._DEAD_AFTER
    os.utime(dead, (old, old))
    backup(ws)
    assert not dead.exists() and alive.exists()  # the other one can be of a backup that runs


FULL = """
import resource, sys
from mind_mem.evidence_objects import EvidenceAction, EvidenceChain
path = sys.argv[1]
chain = EvidenceChain(path)
def add(text, to=chain): to.create(action=EvidenceAction.VERIFY, actor="me", target_block_id=text, target_file="f.md", payload=b"x")
add("one")
size = len(open(path, "rb").read())
resource.setrlimit(resource.RLIMIT_FSIZE, (size + 40, resource.RLIM_INFINITY))
try:
    add("two")
    print("written")
except OSError as exc:
    print("refused")
resource.setrlimit(resource.RLIMIT_FSIZE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
print(len(open(path, "rb").read()) - size)
add("three", EvidenceChain(path))
print(len(EvidenceChain(path)))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="a limit of the file size stands for the full disk")
def test_a_full_disk_leaves_no_half_line_in_the_ledger(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-c", FULL, str(tmp_path / "chain.jsonl")], capture_output=True, text=True, encoding="utf-8", timeout=60
    )
    assert done.stdout.split() == ["refused", "0", "2"], done.stderr


def test_half_a_line_in_the_ledger_names_the_way_out_and_it_works(tmp_path: Path, monkeypatch) -> None:
    """A ledger does not heal itself. The refusal names the command that seals it, and after that a restore runs."""
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    ws = make(tmp_path / "ws", "first", sealed=False)
    archive = backup(ws)

    def run(module: str, *args: str) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, "-m", f"mind_mem.{module}", *args]
        return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60)

    restore = ("backup_restore", "restore", str(ws), "-i", archive, "--force")
    assert run(*restore).returncode == 0
    ledger = ws / "memory" / "evidence_chain.jsonl"
    whole = ledger.read_bytes()
    ledger.write_bytes(whole + whole.splitlines()[-1][:80])
    refused = run(*restore)
    assert refused.returncode and "mm chain recover" in refused.stderr
    assert run("mm_cli", "chain", "recover", str(ws), "--confirm").returncode == 0
    assert run(*restore).returncode == 0


# --- a folder where the salt is a file --------------------------------------


def test_a_salt_that_is_a_folder_is_named(ws: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    archive = backup(ws)
    (ws / KEYS / "salt").unlink()
    (ws / KEYS / "salt").mkdir()
    code, _out, err = _command(monkeypatch, capsys, "restore", str(ws), "-i", archive, "--force")
    assert code == 1 and "nothing was written" in err and "is a folder" in err and "no archive" not in err
    with pytest.raises(ArchiveRefused, match="move that folder away"):
        restore_workspace(str(ws), archive)


# --- the settings of the workspace ------------------------------------------


def test_files_that_the_settings_do_not_open_are_named(ws: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    pytest.importorskip("cryptography")
    other = tmp_path / "other"
    for rel in FILES:
        (other / rel).parent.mkdir(parents=True, exist_ok=True)
        (other / rel).write_bytes(text(rel, "service"))
    (other / "mind-mem.json").write_text(json.dumps({"v4": {"tenant_kms": {"enabled": True}}}), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_KMS_MASTER_KEY_B64", "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVoxMjM0NTY=")
    encrypt_workspace(str(other))
    archive = backup(other, "other.tar.gz")
    code, _out, err = _command(monkeypatch, capsys, "restore", str(ws), "-i", archive, "--force")
    assert code == 0 and "do not open with the settings of this workspace" in err and "v4.tenant_kms" in err
    (ws / "mind-mem.json").write_bytes((other / "mind-mem.json").read_bytes())
    assert get_block_store(str(ws)).get_all()
    code, _out, err = _command(monkeypatch, capsys, "restore", str(ws), "-i", archive, "--force")
    assert code == 0 and "do not open" not in err

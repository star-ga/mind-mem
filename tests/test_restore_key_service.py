# Copyright 2026 STARGA, Inc.
"""A backup in key service mode is checked by what the archive and its workspace say, not by the environment of the process.

The check asked the running configuration whether the mode was on. With ``MIND_MEM_WORKSPACE`` on another workspace, or
into a new folder, a good backup was refused, and the text blamed the passphrase.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS, SEALED, backup, make, read, text, tree

from mind_mem.archive_members import ArchiveRefused
from mind_mem.backup_keys import manifest_of, unopened
from mind_mem.backup_restore import backup_workspace, restore_workspace
from mind_mem.encryption import _KMS_DEK_FILE, _KMS_MASTER_ENV, _MAGIC_KMS, EncryptionManager

pytest.importorskip("cryptography")
MODE = json.dumps({"v4": {"tenant_kms": {"enabled": True}}})


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace in key service mode, and a process whose variables name none."""
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv(_KMS_MASTER_ENV, base64.b64encode(os.urandom(32)).decode())
    for name in ("MIND_MEM_WORKSPACE", "MIND_MEM_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    root = make(tmp_path / "ws", "first", sealed=False)
    (root / "mind-mem.json").write_text(MODE, encoding="utf-8")
    for rel in SEALED:
        EncryptionManager(str(root), GOOD).encrypt_file(str(root / rel))
    assert (root / SEALED[0]).read_bytes()[:6] == _MAGIC_KMS, "the mode is a fact of the workspace that is named"
    return root


def test_it_goes_into_a_new_folder_and_opens_there(ws: Path, tmp_path: Path) -> None:
    archive, there = backup(ws), tmp_path / "there"
    assert manifest_of(archive)["sealed_with"] == ["key service"] and "master key" in manifest_of(archive)["note"]
    assert unopened(archive) == ([], "")
    assert restore_workspace(str(there), archive)["left_in_archive"] == []
    assert (there / KEYS / _KMS_DEK_FILE).read_bytes() == (ws / KEYS / _KMS_DEK_FILE).read_bytes()
    assert [read(there, rel) for rel in SEALED] == [text(rel, "first") for rel in SEALED]


@pytest.mark.parametrize("process", ["another workspace", "itself", "none"])
def test_it_goes_over_itself_whatever_the_process_names(ws: Path, tmp_path: Path, monkeypatch, process: str) -> None:
    plain = make(tmp_path / "plain", "own", sealed=False)
    if process != "none":
        monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws if process == "itself" else plain))
    said: list[str] = []
    archive = backup_workspace(str(ws), str(tmp_path / "b.tar.gz"), say=said.append)
    assert not [line for line in said if line.startswith("WARNING")]
    (ws / SEALED[0]).unlink()
    got = restore_workspace(str(ws), archive, force=True)
    assert got["moved_aside"] is None and read(ws, SEALED[0]) == text(SEALED[0], "first")


@pytest.mark.parametrize(
    ("master", "cause"),
    [(None, "is not set"), ("not a key", "not a usable key"), (base64.b64encode(b"z" * 32).decode(), "does not open the data key")],
)
def test_the_refusal_names_the_real_cause(ws: Path, tmp_path: Path, monkeypatch, master: str | None, cause: str) -> None:
    archive, before = backup(ws), tree(ws)
    if master is None:
        monkeypatch.delenv(_KMS_MASTER_ENV)
    else:
        monkeypatch.setenv(_KMS_MASTER_ENV, master)
    for place in (ws, tmp_path / "there"):
        with pytest.raises(ArchiveRefused) as said:
            restore_workspace(str(place), archive, force=True)
        assert cause in str(said.value) and _KMS_MASTER_ENV in str(said.value) and "passphrase at hand" not in str(said.value)
    assert tree(ws) == before and unopened(archive)[0] == list(SEALED)


def test_a_mixed_archive_opens_each_file_in_its_own_way(ws: Path, tmp_path: Path, monkeypatch) -> None:
    (ws / "mind-mem.json").write_text("{}", encoding="utf-8")
    (ws / "tasks" / "OLD.md").write_bytes(b"# old\n")
    EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / "tasks" / "OLD.md"))
    archive = backup(ws)
    assert manifest_of(archive)["sealed_with"] == ["key service", "passphrase"] and unopened(archive) == ([], "")
    assert restore_workspace(str(tmp_path / "there"), archive)["restored"]


def test_a_workspace_without_the_mode_stays_in_the_other_one(tmp_path: Path, ws: Path) -> None:
    plain = make(tmp_path / "plain", "own")
    assert (plain / SEALED[0]).read_bytes()[:6] == b"MMENC1" and not (plain / KEYS / _KMS_DEK_FILE).exists()

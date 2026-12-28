# Copyright 2026 STARGA, Inc.
"""In key service mode nothing is sealed with another key in silence: not when the data key is lost, not when the master key is bad.

With the salt in its place and only the wrapped data key gone, a start made a new data key. After that each sealed file
reported tampering, and the key folder looked whole. With a master key that is no key, files were sealed with the passphrase.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS, SEALED, backup, make, read, text, tree
from test_restore_key_service import MODE, ws  # noqa: F401 - the workspace in key service mode

from mind_mem import sealed_presence, tenant_kms
from mind_mem.backup_restore import restore_workspace
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import _KMS_DEK_FILE, _KMS_MASTER_ENV, _MAGIC_KMS, EncryptionManager
from mind_mem.key_service import MasterKeyUnusable
from mind_mem.sealed_presence import DataKeyMissing
from mind_mem.storage import get_block_store
from mind_mem.storage.refusal import StoreRefused, cause_of_start

pytest.importorskip("cryptography")
DEK = Path(KEYS, _KMS_DEK_FILE)
PLAIN = "memory/2026-01-01.md"


def test_a_start_refuses_and_makes_nothing(ws: Path) -> None:  # noqa: F811
    (ws / DEK).unlink()
    before = tree(ws)
    with pytest.raises(DataKeyMissing) as said:
        EncryptionManager(str(ws), GOOD)
    message = str(said.value).replace(repr(os.sep)[1:-1], "/")  # the paths are quoted, so Windows shows each separator twice
    assert _KMS_DEK_FILE in message and any(rel in message for rel in SEALED) and "mind-mem-backup restore" in message
    assert cause_of_start(said.value) == "data_key_missing" and tree(ws) == before


def test_a_read_through_the_store_refuses_with_that_cause(ws: Path) -> None:  # noqa: F811
    (ws / DEK).unlink()
    with pytest.raises(StoreRefused) as said:
        get_block_store(str(ws)).get_by_id("D-20260101-001")
    assert said.value.cause == "data_key_missing" and not (ws / DEK).exists()


@pytest.mark.parametrize("force", [False, True])
def test_a_restore_puts_it_back(ws: Path, force: bool) -> None:  # noqa: F811
    archive = backup(ws)
    (ws / DEK).unlink()
    restore_workspace(str(ws), archive, force=force)
    assert [read(ws, rel) for rel in SEALED] == [text(rel, "first") for rel in SEALED]


def test_the_mode_can_start_on_a_workspace_that_the_passphrase_sealed(tmp_path: Path, ws: Path) -> None:  # noqa: F811
    """A file of the older form was sealed with no data key, so the first one is made, and both forms open."""
    old = make(tmp_path / "old", "older", sealed=False)
    master = os.environ.pop(_KMS_MASTER_ENV)
    EncryptionManager(str(old), GOOD).encrypt_file(str(old / SEALED[0]))
    os.environ[_KMS_MASTER_ENV] = master
    (old / "mind-mem.json").write_text(MODE, encoding="utf-8")
    EncryptionManager(str(old), GOOD).encrypt_file(str(old / SEALED[1]))
    assert (old / DEK).is_file() and (old / SEALED[1]).read_bytes()[:6] == _MAGIC_KMS != (old / SEALED[0]).read_bytes()[:6]
    assert [read(old, rel) for rel in SEALED] == [text(rel, "older") for rel in SEALED]


def test_a_workspace_too_large_to_look_at_refuses(ws: Path) -> None:  # noqa: F811
    for rel in SEALED:
        (ws / rel).unlink()
    with pytest.raises(DataKeyMissing, match="more than 2 entries"):
        sealed_presence.refuse_if_data_key_lost(str(ws), str(ws / "gone"), limit=2)
    assert sealed_presence.refuse_if_data_key_lost(str(ws), str(ws / "gone")) is None


@pytest.mark.parametrize("master", [base64.b64encode(b"8 bytes!").decode(), "not a key", "%%%"], ids=["short", "words", "signs"])
def test_a_master_key_that_is_no_key_refuses_the_start(ws: Path, monkeypatch, master: str) -> None:  # noqa: F811
    monkeypatch.setenv(_KMS_MASTER_ENV, master)
    before = tree(ws)
    with pytest.raises(MasterKeyUnusable, match=_KMS_MASTER_ENV) as said:
        EncryptionManager(str(ws), GOOD)
    assert cause_of_start(said.value) == "data_key_unusable" and master not in str(said.value)
    with pytest.raises(StoreRefused):
        get_block_store(str(ws))
    assert tree(ws) == before


@pytest.mark.parametrize("lost", ["the master key", "the package"])
def test_a_workspace_with_a_data_key_is_not_sealed_with_the_passphrase(ws: Path, monkeypatch, lost: str) -> None:  # noqa: F811
    if lost == "the package":
        monkeypatch.setattr(tenant_kms, "_has_cryptography", lambda: False)
    else:
        monkeypatch.delenv(_KMS_MASTER_ENV)
    manager = EncryptionManager(str(ws), GOOD)
    with pytest.raises(StoreRefused) as said:
        manager.encrypt_file(str(ws / PLAIN))
    assert said.value.cause == "data_key_unusable" and (ws / PLAIN).read_bytes() == text(PLAIN, "first")
    (ws / "decisions" / "OTHER.md").write_bytes(text(PLAIN, "other"))
    got = encrypt_workspace(str(ws))
    assert got["encrypted"] == 0 and got["failed"] == 1 + len(SEALED), "a file that cannot be opened here is not called sealed"
    assert (ws / "decisions" / "OTHER.md").read_bytes() == text(PLAIN, "other")


def test_a_workspace_that_left_the_mode_seals_with_the_passphrase(ws: Path, monkeypatch) -> None:  # noqa: F811
    (ws / "mind-mem.json").write_text("{}", encoding="utf-8")
    monkeypatch.delenv(_KMS_MASTER_ENV)
    EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / PLAIN))
    assert read(ws, PLAIN) == text(PLAIN, "first")

# Copyright 2026 STARGA, Inc.
"""A lost data key of the key service is never replaced by a new one while a file that it sealed is there.

With the salt in its place and only the wrapped data key gone, a start or a read made a new data key in silence. After
that each sealed file reported tampering, and the key folder looked whole.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS, SEALED, backup, make, read, text, tree
from test_restore_key_service import MODE, ws  # noqa: F401 - the workspace in key service mode

from mind_mem import sealed_presence
from mind_mem.backup_restore import restore_workspace
from mind_mem.encryption import _KMS_DEK_FILE, _KMS_MASTER_ENV, _MAGIC_KMS, EncryptionManager
from mind_mem.salt_place import SaltUnusable, try_key
from mind_mem.sealed_presence import DataKeyMissing
from mind_mem.storage import get_block_store
from mind_mem.storage.refusal import StoreRefused, cause_of_start

pytest.importorskip("cryptography")
DEK = Path(KEYS, _KMS_DEK_FILE)


def test_a_start_refuses_and_makes_nothing(ws: Path) -> None:  # noqa: F811
    (ws / DEK).unlink()
    before = tree(ws)
    with pytest.raises(DataKeyMissing) as said:
        EncryptionManager(str(ws), GOOD)
    message = str(said.value)
    assert _KMS_DEK_FILE in message and SEALED[0] in message.replace(os.sep, "/") and "mind-mem-backup restore" in message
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
    got = restore_workspace(str(ws), archive, force=force)
    kept = [p.name for p in Path(got["moved_aside"]).rglob("*") if p.is_file()]
    assert set(kept) <= {"salt", "salt.check"}, "only what was left of the key folder went aside, no file of the corpus"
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


def test_the_try_of_a_key_folder_makes_no_data_key(ws: Path) -> None:  # noqa: F811
    (ws / DEK).unlink()
    before = tree(ws)
    with pytest.raises(ValueError):
        try_key(str(ws), GOOD).decrypt((ws / SEALED[0]).read_bytes())  # type: ignore[attr-defined]
    assert tree(ws) == before
    (ws / DEK).write_text("not a data key", encoding="utf-8")
    with pytest.raises(SaltUnusable, match="data key of 'ws'"):
        try_key(str(ws), GOOD)

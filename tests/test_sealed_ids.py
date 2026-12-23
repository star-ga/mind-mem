# Copyright 2026 STARGA, Inc.
"""A create does not decrypt every sealed file again to learn that its id is free.

The ids of a sealed file are remembered in memory under the file's own MAC. What is remembered never hides a changed
file, a damaged file or a wrong key: each of those is read in full, and refuses where it refused before.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mind_mem import sealed_ids
from mind_mem.block_create import BlockExistsError, create_verified
from mind_mem.block_store_encrypted import EncryptedBlockStore
from mind_mem.encryption import EncryptionManager
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init
from mind_mem.storage.refusal import StoreRefused

PASSPHRASE = "sealed-ids-passphrase"
FILES = 25


def _block(block_id: str) -> str:
    return f"[{block_id}]\nName: x\nStatus: active\nStatement: The record {block_id}.\n\n---\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    monkeypatch.setattr(sealed_ids, "_known", type(sealed_ids._known)())
    root = str(tmp_path / "ws")
    init(root, backend="encrypted")
    em = EncryptionManager(root, PASSPHRASE)
    for i in range(FILES):
        path = Path(root, "entities", f"f{i:02d}.md")
        path.write_text(_block(f"PRJ-F{i:02d}"), encoding="utf-8")
        em.encrypt_file(str(path))
    return root


@pytest.fixture
def decrypts(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    seen: list[int] = []
    real = EncryptionManager.decrypt

    def counted(self: EncryptionManager, data: bytes) -> bytes:
        seen.append(len(data))
        return real(self, data)

    monkeypatch.setattr(EncryptionManager, "decrypt", counted)
    return seen


def _create(ws: str, block_id: str) -> None:
    record = {"_id": block_id, "Date": "2026-02-01", "Status": "active", "Type": "decision", "Statement": "New."}
    with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="t"):
        create_verified(_store(ws), record)


def _store(ws: str, passphrase: str = PASSPHRASE) -> Any:
    return EncryptedBlockStore(ws, passphrase=passphrase)


def _file(ws: str, i: int = 3) -> Path:
    return Path(ws, "entities", f"f{i:02d}.md")


def test_a_later_create_decrypts_a_fixed_number_of_files(ws: str, decrypts: list[int]) -> None:
    _create(ws, "D-20260201-001")
    assert len(decrypts) >= FILES
    decrypts.clear()
    _create(ws, "D-20260201-002")
    assert len(decrypts) < 5, f"{len(decrypts)} decrypts with {FILES} sealed files"


def test_an_id_that_a_sealed_file_gained_since_is_taken(ws: str) -> None:
    assert _store(ws).get_by_id("D-20260201-009") is None
    em, path = EncryptionManager(ws, PASSPHRASE), _file(ws)
    em.decrypt_file_in_place(str(path))
    path.write_text(path.read_text(encoding="utf-8") + _block("D-20260201-009"), encoding="utf-8")
    em.encrypt_file(str(path))
    with pytest.raises(BlockExistsError):
        _create(ws, "D-20260201-009")


@pytest.mark.parametrize("at", [30, -1], ids=["ciphertext", "mac"])
def test_a_file_damaged_after_it_was_read_refuses(ws: str, at: int) -> None:
    assert _store(ws).get_by_id("PRJ-NONE") is None
    data = bytearray(_file(ws).read_bytes())
    data[at] ^= 1
    _file(ws).write_bytes(bytes(data))
    with pytest.raises(StoreRefused, match="cannot decrypt"):
        _store(ws).get_by_id("PRJ-NONE")


def test_a_wrong_passphrase_refuses_after_the_right_one_read_the_files(ws: str) -> None:
    assert _store(ws).get_by_id("PRJ-NONE") is None
    with pytest.raises(StoreRefused, match="cannot decrypt"):
        _store(ws, "another-passphrase").get_by_id("PRJ-NONE")


def test_a_file_that_only_the_retained_salt_opens_is_not_remembered(ws: str) -> None:
    keys = Path(ws, ".mind-mem-keys")
    old, new = (keys / "salt").read_bytes(), bytes(range(len((keys / "salt").read_bytes())))
    (keys / "salt.previous").write_bytes(old)
    (keys / "salt").write_bytes(new)
    assert _store(ws).get_by_id("PRJ-NONE") is None
    (keys / "salt.previous").unlink()
    with pytest.raises(StoreRefused, match="cannot decrypt"):
        _store(ws).get_by_id("PRJ-NONE")


def test_a_file_of_the_other_envelope_and_a_plain_file_take_the_full_read(ws: str, tmp_path: Path) -> None:
    em, other = EncryptionManager(ws, PASSPHRASE), tmp_path / "other.md"
    for content in (b"MMKMS1" + b"x" * 80, _block("PRJ-A").encode(), b""):
        other.write_bytes(content)
        assert sealed_ids.absent(em, str(other), "PRJ-NONE") is False
    assert sealed_ids.absent(em, str(tmp_path / "gone.md"), "PRJ-NONE") is False


def test_what_is_remembered_is_bounded_and_never_written(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sealed_ids, "MAX_FILES", 4)
    before = {p for p in Path(ws).rglob("*") if p.is_file()}
    assert (_store(ws).get_by_id("PRJ-F24") or {})["_id"] == "PRJ-F24"
    assert len(sealed_ids._known) == 4
    assert {p for p in Path(ws).rglob("*") if p.is_file()} == before
    assert not [p for p in before if b"PRJ-F24" in p.read_bytes()]

# Copyright 2026 STARGA, Inc.
"""A delete on an encrypted store: one key derivation, true copy names, and a refusal that names its cause."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CLEAR, DER, DOORS, LATE, SRC, TSK, blk, derived, make, write

from mind_mem import encryption, http_transport
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.storage import get_block_store

PASS = "erase-on-an-encrypted-store"
ROOT, SHARED = "decisions/DECISIONS.md", "shared/decisions/DECISIONS.md"
BOTH = pytest.mark.parametrize("door", sorted(DOORS))


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = make(tmp_path, monkeypatch)
    config = Path(root, "mind-mem.json")
    data = json.loads(config.read_text(encoding="utf-8"))
    data["block_store"] = {"backend": "encrypted"}
    config.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASS)
    assert encrypt_workspace(root)["failed"] == 0 and _sealed(root, ROOT)
    return root


def _sealed(ws: str, rel: str) -> bool:
    return has_magic(Path(ws, rel).read_bytes())


def _seal(ws: str, rel: str) -> None:
    EncryptionManager(ws, PASS).encrypt_file(str(Path(ws, rel)))
    assert _sealed(ws, rel)


def _status(ws: str, block_id: str) -> Any:
    return (get_block_store(ws).get_by_id(block_id) or {}).get("Status")


def _derivations(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls, real = [], encryption._pbkdf2
    monkeypatch.setattr(encryption, "_pbkdf2", lambda *args, **kwargs: (calls.append(1), real(*args, **kwargs))[1])
    return calls


@BOTH
def test_a_delete_names_a_sealed_copy_and_keeps_every_file_sealed(ws: str, door: str) -> None:
    write(ws, SHARED, blk(SRC))
    _seal(ws, SHARED)
    held = Path(ws, SHARED).read_bytes()
    code, body = DOORS[door](ws)
    assert code == 200 and body["other_copies"] == {SRC: ["shared"]}, body
    assert [_status(ws, bid) for bid in (SRC, DER, TSK)] == [None, "tombstoned", "tombstoned"]
    assert _sealed(ws, ROOT) and _sealed(ws, "tasks/TASKS.md") and Path(ws, SHARED).read_bytes() == held


def test_one_delete_derives_the_key_one_time(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for space in ("shared", "agents/bob", "agents/eve"):
        write(ws, f"{space}/{ROOT}", blk("D-20260101-050"))
        _seal(ws, f"{space}/{ROOT}")
    calls = _derivations(monkeypatch)
    assert DOORS["rest"](ws)[0] == 200 and len(calls) == 1, "the plan or the late pass started a store of its own"
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert (code, body["deleted"]) == (200, 2) and len(calls) == 2, body


@BOTH
def test_a_plain_namespace_file_stays_plain_when_its_block_is_withheld(ws: str, door: str) -> None:
    write(ws, SHARED, derived(LATE))
    assert DOORS[door](ws)[0] == 200
    text = Path(ws, SHARED).read_text(encoding="utf-8")
    assert "Status: tombstoned" in text and LATE in text


@BOTH
def test_a_sealed_block_of_a_namespace_refuses_the_erase_before_any_write(ws: str, door: str) -> None:
    write(ws, SHARED, derived(LATE))
    _seal(ws, SHARED)
    before = {rel: Path(ws, rel).read_bytes() for rel in (ROOT, SHARED, "tasks/TASKS.md")}
    code, body = DOORS[door](ws)
    assert code in (0, 403) and "is ciphertext under a namespace root" in body["detail"], body
    assert {rel: Path(ws, rel).read_bytes() for rel in before} == before


@BOTH
def test_a_file_that_does_not_open_is_answered_with_its_cause(ws: str, door: str) -> None:
    path = Path(ws, ROOT)
    path.write_bytes(path.read_bytes()[:-1] + bytes([path.read_bytes()[-1] ^ 1]))
    before = path.read_bytes()
    code, body = DOORS[door](ws)
    assert code in (0, 500) and (body["code"], body["cause"]) == ("encrypted_store_refused", "decrypt_failed"), body
    assert ws not in json.dumps(body) and body.get("status") != "deleted" and path.read_bytes() == before


@BOTH
def test_a_namespace_file_that_does_not_open_refuses_the_erase(ws: str, door: str) -> None:
    write(ws, SHARED, blk(SRC))
    _seal(ws, SHARED)
    path = Path(ws, SHARED)
    path.write_bytes(path.read_bytes()[:-1] + bytes([path.read_bytes()[-1] ^ 1]))
    before = {rel: Path(ws, rel).read_bytes() for rel in (ROOT, SHARED)}
    code, body = DOORS[door](ws)
    assert code in (0, 403) and body["verified"] is False and "shared cannot be read (StoreRefused" in body["detail"], body
    assert {rel: Path(ws, rel).read_bytes() for rel in before} == before


def test_a_store_made_beside_another_reads_its_own_folder(ws: str) -> None:
    write(ws, SHARED, blk(LATE))
    _seal(ws, SHARED)
    store = get_block_store(ws)
    other = store.beside(str(Path(ws, "shared")))  # type: ignore[attr-defined]
    assert [block["_id"] for block in other.get_all()] == [LATE]
    assert store.get_by_id(LATE) is None and store.get_by_id(SRC) is not None, "the first store reads its own folder still"

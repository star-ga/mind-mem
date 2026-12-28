# Copyright 2026 STARGA, Inc.
"""A file counts as sealed when a key opens it. The six letters of the header prove nothing, and an empty file is not sealed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _sealed_ws import GOOD, SEALED, fewer_rounds, make, text

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.mcp.tools.encryption import encrypt_file

LOOKS_SEALED = b"MMENC1 is how a sealed file starts, and this is plain text of a person who knows that.\n" * 3


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fewer_rounds(monkeypatch)
    root = make(tmp_path / "ws", "first", sealed=False)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    EncryptionManager(str(root), GOOD)  # it was opened before: its salt is there
    return root


def _tool(path: Path) -> dict:
    return json.loads(encrypt_file(str(path)))


def test_the_tool_says_true_for_a_file_that_opens(ws: Path) -> None:
    target = ws / SEALED[0]
    assert _tool(target)["encrypted"] is True and has_magic(target.read_bytes())
    sealed = target.read_bytes()
    assert _tool(target)["encrypted"] is True and target.read_bytes() == sealed, "a second seal changes nothing"
    assert EncryptionManager(str(ws), GOOD).decrypt(sealed) == text(SEALED[0], "first")


@pytest.mark.parametrize("held", [LOOKS_SEALED, b"MMENC1", b"MMKMS1" + LOOKS_SEALED], ids=["text", "six letters", "the other form"])
def test_plain_text_that_starts_as_a_sealed_file_is_no_success(ws: Path, held: bytes) -> None:
    target = ws / SEALED[0]
    target.write_bytes(held)
    got = _tool(target)
    assert "encrypted" not in got and "error" in got and target.read_bytes() == held
    with pytest.raises(ValueError, match="no key at hand opens it"):
        EncryptionManager(str(ws), GOOD).encrypt_file(str(target))


def test_an_empty_file_is_not_called_sealed(ws: Path) -> None:
    (ws / SEALED[0]).write_bytes(b"")
    got = _tool(ws / SEALED[0])
    assert got["encrypted"] is False and "empty" in got["note"] and (ws / SEALED[0]).read_bytes() == b""


def test_the_seal_run_counts_such_a_file_as_failed(ws: Path) -> None:
    (ws / SEALED[0]).write_bytes(LOOKS_SEALED)
    got = encrypt_workspace(str(ws))
    assert got["failed"] == 1 and got["encrypted"] == 1 and (ws / SEALED[0]).read_bytes() == LOOKS_SEALED
    assert encrypt_workspace(str(ws)) == {"encrypted": 0, "skipped": 1, "failed": 1}

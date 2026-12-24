# Copyright 2026 STARGA, Inc.
"""A write that finds the keys busy or changed is a refusal of the store at each door, with its cause.

The key error was no refusal: a proposal raised it out of the tool, and a delete answered ``delete_failed`` with no reason.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest
from _sealed_ws import GOOD, KEYS, fewer_rounds, tree
from test_sealed_places import _make as make_ws

from mind_mem import key_check
from mind_mem.encryption import EncryptionManager
from mind_mem.mcp.tools.governance import propose_update
from mind_mem.mcp.tools.memory_ops import delete_memory_item
from mind_mem.storage.refusal import REFUSAL_CODE, StoreRefused, refusal_body

LONG = "because the reason is written down here in full for the reader"
DOORS: dict[str, Callable[[], str]] = {
    "delete_memory_item": lambda: delete_memory_item("D-20260101-001"),
    "propose_update": lambda: propose_update(
        block_type="decision", statement="The fifth rack moves to plan seven next week.", rationale=LONG
    ),
}


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fewer_rounds(monkeypatch)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    root = Path(make_ws(tmp_path))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    real = key_check.rotation_lock
    monkeypatch.setattr(key_check, "rotation_lock", lambda folder, why=None, *, wait=0.2: real(folder, why, wait=min(wait, 0.2)))
    return root


@pytest.mark.parametrize("door", DOORS)
def test_a_door_beside_a_rotation_answers_the_refusal(ws: Path, door: str) -> None:
    lock = ws / KEYS / "rotation.lock"
    lock.write_text(str(os.getppid()), encoding="utf-8")  # a live process that is not this one
    corpus = {rel: data for rel, data in tree(ws).items() if rel.endswith(".md")}
    try:
        said = json.loads(DOORS[door]())
    except StoreRefused as exc:  # with no server around the tool the refusal comes out as it is; a server gives its body
        said = refusal_body(exc)
    assert (said["code"], said["cause"], said["workspace"]) == (REFUSAL_CODE, "keys_changed", ws.name)
    assert {rel: data for rel, data in tree(ws).items() if rel.endswith(".md")} == corpus
    lock.unlink()
    assert "code" not in json.loads(DOORS[door]()), "the control: with no rotation the door does its work"


@pytest.mark.parametrize(
    ("change", "cause"),
    [("the salt", "keys_changed"), ("the passphrase", "decrypt_failed"), ("a cut check", "start_failed"), ("the gap", "keys_changed")],
)
def test_each_key_refusal_has_its_cause(ws: Path, change: str, cause: str) -> None:
    manager = EncryptionManager(str(ws), GOOD if change != "the passphrase" else "another-passphrase")
    salt, check = ws / KEYS / "salt", ws / KEYS / "salt.check"
    if change == "the salt":
        salt.write_bytes(bytes(32))
    elif change == "a cut check":
        check.write_bytes(b"cut")
    elif change == "the gap":
        check.write_bytes(bytes(32) + check.read_bytes()[32:])
        (ws / KEYS / "salt.next").write_bytes(bytes(64))
    with pytest.raises(key_check.WorkspaceKeyError) as said, key_check.sealing(manager):
        key_check.refuse(manager)
    assert said.value.cause == cause and refusal_body(said.value)["workspace"] == ws.name
    assert isinstance(said.value, ValueError), "a caller of the library that catches the older class still does"

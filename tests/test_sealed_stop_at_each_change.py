# Copyright 2026 STARGA, Inc.
"""A process that ends dead inside a write of a sealed workspace leaves no text of it in the clear, at any of its changes.

The store opened the sealed file on disk for the time of a write, a delete or a compaction. A stop in that time left the
whole file plain, and each later write kept it plain.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from _sealed_ws import GOOD, fewer_rounds

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.compaction import compact_signals
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.governance_gate import get_gate
from mind_mem.storage import get_block_store

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="the stop is made in a forked child")
WORD = "qvzstopleak"
FIRST = "D-20260101-001"
JOURNAL = "deleted_blocks.jsonl"  # the record of a deleted block, plain by its own rule
CHANGES = ("replace", "rename", "unlink", "remove")


def _block(number: int, kind: str = "D") -> dict[str, str]:
    said = f"the {WORD} service uses plan {number}"
    return {"_id": f"{kind}-20260101-00{number}", "Date": "2020-01-01", "Status": "active", "Statement": said}


def _write(ws: str, number: int) -> None:
    with get_gate(ws).admit_proposal(proposal_id="P-1", content="[]", actor="t"):
        get_block_store(ws).write_block(_block(number))


def _delete(ws: str) -> None:
    with get_gate(ws).admit_delete(FIRST, rationale="t", actor="t"):
        assert get_block_store(ws).delete_block(FIRST)


DOORS: dict[str, Callable[[str], object]] = {
    "create": lambda ws: _write(ws, 7),
    "update": lambda ws: _write(ws, 1),
    "delete": _delete,
    "compact": lambda ws: compact_signals(ws, days=1),
}


@pytest.fixture
def template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fewer_rounds(monkeypatch)
    root = tmp_path / "template"
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    text = "\n".join("[{_id}]\nDate: {Date}\nStatus: {Status}\nStatement: {Statement}\n".format(**_block(n)) for n in (1, 2))
    signals = text.replace("[D-", "[SIG-").replace("Status: active", "Status: resolved", 1)
    for rel, body in (("decisions/DECISIONS.md", text), ("intelligence/SIGNALS.md", signals)):
        (root / rel).parent.mkdir(parents=True)
        (root / rel).write_text(body, encoding="utf-8")
    (root / "memory").mkdir()
    (root / "mind-mem.json").write_text('{"block_store": {"backend": "encrypted"}}', encoding="utf-8")
    assert encrypt_workspace(str(root))["failed"] == 0
    return root


def _stops(door: Callable[[str], object], ws: Path, at: int, after: bool) -> bool:
    """Run *door* in a child that ends dead at its change number *at*; False when the door had no such change."""
    pid = os.fork()
    if pid:
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        assert code in (0, 7), "the door failed in the child"
        return code == 7
    seen = [0]

    def counted(real: Callable[..., None]) -> Callable[..., None]:
        def change(*args: object, **kwargs: object) -> None:
            seen[0] += 1
            if seen[0] == at and not after:
                os._exit(7)
            real(*args, **kwargs)
            if seen[0] == at:
                os._exit(7)

        return change

    code = 1
    try:
        for name in CHANGES:
            setattr(os, name, counted(getattr(os, name)))
        door(str(ws))
        code = 0
    finally:
        os._exit(code)
    return False


def _plain(ws: Path) -> list[str]:
    return [str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_file() and p.name != JOURNAL and WORD.encode() in p.read_bytes()]


@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("door", DOORS)
def test_no_stop_leaves_text_in_the_clear(template: Path, tmp_path: Path, door: str, after: bool) -> None:
    ws, stops = tmp_path / "ws", 0
    while True:
        shutil.rmtree(ws, ignore_errors=True)
        shutil.copytree(template, ws)
        if not _stops(DOORS[door], ws, stops + 1, after):
            break
        stops += 1
        assert _plain(ws) == [], f"stop {stops} of {door}"
        for path in ws.glob("*/*.md"):
            data = path.read_bytes()
            assert has_magic(data) and WORD.encode() in EncryptionManager(str(ws), GOOD).decrypt(data), f"{path.name} at stop {stops}"
    assert stops >= 3, "the door made its changes in the child"
    assert _plain(ws) == []
    DOORS["create"](str(ws))
    assert get_block_store(str(ws)).get_by_id("D-20260101-007")

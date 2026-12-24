# Copyright 2026 STARGA, Inc.
"""A deleted block of a sealed file, and the lists that ``mm index`` writes, hold no text of that file in the clear.

The journal of deletions kept the whole removed block in plain text, and ``index.md`` and ``log.md`` had the first line of
each block of a sealed file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from _sealed_ws import GOOD, NEXT, fewer_rounds, tree

from mind_mem import mm_cli
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.deletion_journal import JOURNAL, deleted_blocks
from mind_mem.derivation_closure import ClosureRefused
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.governance_gate import get_gate
from mind_mem.memory_index import SEALED_TEXT, generate_index
from mind_mem.sealed_values import is_value
from mind_mem.storage import get_block_store
from mind_mem.storage.refusal import StoreRefused

WORD = "qvzjournal"
FIRST, SECOND, TASK = "D-20260101-001", "D-20260101-002", "T-20260101-001"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fewer_rounds(monkeypatch)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(tmp_path / "ws"))
    root = tmp_path / "ws"
    for rel, ids in (("decisions/DECISIONS.md", (FIRST, SECOND)), ("tasks/TASKS.md", (TASK,))):
        (root / rel).parent.mkdir(parents=True)
        body = "\n".join(f"[{i}]\nDate: 2026-01-01\nStatus: active\nStatement: the {WORD} service of {i}\n" for i in ids)
        (root / rel).write_text(body, encoding="utf-8")
    (root / "memory").mkdir()
    (root / "mind-mem.json").write_text('{"block_store": {"backend": "encrypted"}}', encoding="utf-8")
    return root


def _delete(ws: Path, block_id: str) -> None:
    with get_gate(str(ws)).admit_delete(block_id, rationale="t", actor="t"):
        assert get_block_store(str(ws)).delete_block(block_id)


def _lines(ws: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (ws / JOURNAL).read_text(encoding="utf-8").splitlines()]


def _plain(ws: Path) -> list[str]:
    return sorted(str(p.relative_to(ws)) for p in ws.rglob("*") if p.is_file() and WORD.encode() in p.read_bytes())


def test_a_plain_workspace_keeps_its_journal_as_before(ws: Path) -> None:
    _delete(ws, FIRST)
    (line,) = _lines(ws)
    assert line["block_id"] == FIRST and f"the {WORD} service of {FIRST}" in line["content"] and list(deleted_blocks(str(ws))) == [line]


def test_the_text_of_a_deleted_block_is_sealed_and_comes_back(ws: Path) -> None:
    encrypt_workspace(str(ws))
    _delete(ws, FIRST)
    (line,) = _lines(ws)
    assert line["block_id"] == FIRST and line["deleted_at"] and is_value(line["content"]) and _plain(ws) == []
    (opened,) = deleted_blocks(str(ws))
    assert opened["content"].startswith(f"[{FIRST}]") and f"the {WORD} service of {FIRST}" in opened["content"]


def test_only_the_block_of_a_sealed_file_is_sealed(ws: Path) -> None:
    EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / "decisions" / "DECISIONS.md"))
    _delete(ws, FIRST)
    _delete(ws, TASK)
    assert [is_value(line["content"]) for line in _lines(ws)] == [True, False]
    assert [f"[{i}]" in e["content"] for i, e in zip((FIRST, TASK), deleted_blocks(str(ws)))] == [True, True]


def test_a_rotation_takes_the_journal_along(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    encrypt_workspace(str(ws))
    _delete(ws, FIRST)
    sealed = [str(p) for p in ws.glob("*/*.md") if has_magic(p.read_bytes())]
    EncryptionManager(str(ws), GOOD).rotate_key(NEXT, sealed)
    with pytest.raises(StoreRefused) as said:
        list(deleted_blocks(str(ws)))
    assert said.value.cause == "decrypt_failed"
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", NEXT)
    assert [WORD in e["content"] for e in deleted_blocks(str(ws))] == [True]


def test_with_no_key_the_delete_refuses_and_the_journal_says_why(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    encrypt_workspace(str(ws))
    _delete(ws, FIRST)
    before = tree(ws)
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    (ws / "mind-mem.json").write_text("{}", encoding="utf-8")
    with pytest.raises((StoreRefused, ClosureRefused), match="sealed corpus file"):
        _delete(ws, SECOND)
    with pytest.raises(StoreRefused) as said:
        list(deleted_blocks(str(ws)))
    assert said.value.cause == "passphrase_missing"
    assert {k: v for k, v in tree(ws).items() if k != "mind-mem.json"} == {k: v for k, v in before.items() if k != "mind-mem.json"}


@pytest.mark.parametrize("out", [None, "elsewhere"])
def test_the_lists_name_a_sealed_block_without_its_text(ws: Path, tmp_path: Path, out: str | None) -> None:
    EncryptionManager(str(ws), GOOD).encrypt_file(str(ws / "decisions" / "DECISIONS.md"))
    target = tmp_path / out if out else ws
    got = generate_index(str(ws), out_dir=str(target) if out else None)
    assert got.block_count == 3
    for name in ("index.md", "log.md"):
        said = (target / name).read_text(encoding="utf-8")
        assert all(i in said for i in (FIRST, SECOND, TASK)) and said.count(SEALED_TEXT) == 2
        assert f"service of {TASK}" in said and f"service of {FIRST}" not in said
    assert not generate_index(str(ws), out_dir=str(target) if out else None).index_changed


def test_the_command_writes_no_text_of_a_sealed_file(ws: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    encrypt_workspace(str(ws))
    monkeypatch.setattr("sys.argv", ["mm", "index"])
    assert mm_cli.main() == 0
    assert _plain(ws) == [] and os.path.getsize(ws / "index.md") and WORD not in capsys.readouterr().out

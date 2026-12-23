# Copyright 2026 STARGA, Inc.
"""The seam's reader reads a sealed file through the store, and a walk whose blocks go to a derived file skips it.

``start_reader`` gives the reader of the store that it started: on the encrypted store a sealed file gives its blocks,
on a store that cannot decrypt it refuses (``passphrase_missing``), never "no block". ``unsealed_reader`` gives no
block from a sealed file. A JSONL export that a sealed file fed is sealed with the same key.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _sealed_workspace import PASSPHRASE, PLAIN_ID, SEALED_ID, SEALED_SECRET, make_workspace, seal

from mind_mem.storage import corpus_files as seam
from mind_mem.storage.refusal import StoreRefused


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    made = make_workspace(tmp_path)
    seal(made)
    return made


def _ids(read, path: Path) -> list[str]:
    return [b["_id"] for b in read(str(path))]


def test_the_reader_of_the_seam_gives_the_blocks_of_a_sealed_file(ws: Path) -> None:
    read = seam.start_reader(str(ws))
    assert _ids(read, ws / "tasks" / "TASKS.md") == [SEALED_ID]
    assert _ids(read, ws / "decisions" / "DECISIONS.md") == [PLAIN_ID]


def test_with_no_passphrase_the_reader_of_the_seam_refuses_a_sealed_file(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (ws / "mind-mem.json").write_text(json.dumps({"block_store": {"backend": "markdown"}}), encoding="utf-8")
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    read = seam.start_reader(str(ws))
    assert _ids(read, ws / "decisions" / "DECISIONS.md") == [PLAIN_ID]
    with pytest.raises(StoreRefused) as refused:
        read(str(ws / "tasks" / "TASKS.md"))
    assert refused.value.cause == "passphrase_missing"


def test_the_reader_of_a_derived_walk_gives_no_block_of_a_sealed_file(ws: Path) -> None:
    read = seam.unsealed_reader(str(ws))
    assert _ids(read, ws / "tasks" / "TASKS.md") == []
    assert _ids(read, ws / "decisions" / "DECISIONS.md") == [PLAIN_ID]


def test_a_block_keeps_the_reader_that_its_caller_hands_it(ws: Path) -> None:
    read = seam.start_reader(str(ws))
    with seam.starts_once(str(ws), read=read):
        assert seam.start_reader(str(ws)) is read
        assert seam.block_reader(str(ws)) is read
        assert seam.held_store(str(ws)) is read.__self__
    assert seam.block_reader(str(ws)) is None


def test_an_export_that_a_sealed_file_fed_is_sealed_and_holds_every_block(ws: Path, tmp_path: Path) -> None:
    from mind_mem.backup_restore import export_jsonl
    from mind_mem.encryption import EncryptionManager, has_magic

    out = tmp_path / "export.jsonl"
    assert export_jsonl(str(ws), str(out)) == 2
    data = out.read_bytes()
    assert has_magic(data[:8]) and SEALED_SECRET.encode() not in data
    rows = [json.loads(line) for line in EncryptionManager(str(ws), PASSPHRASE).decrypt(data).decode().splitlines()]
    assert sorted(r["_id"] for r in rows) == sorted([PLAIN_ID, SEALED_ID])


def test_an_export_of_plain_files_is_plain_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.backup_restore import export_jsonl

    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    made = make_workspace(tmp_path, backend="markdown")
    out = tmp_path / "export.jsonl"
    assert export_jsonl(str(made), str(out)) == 2
    assert sorted(json.loads(line)["_id"] for line in out.read_text(encoding="utf-8").splitlines()) == sorted([PLAIN_ID, SEALED_ID])


def test_the_category_files_take_no_block_of_a_sealed_file(ws: Path) -> None:
    from mind_mem.category_distiller import CategoryDistiller

    CategoryDistiller().distill(str(ws))
    folder = ws / "categories"
    held = [p.name for p in folder.rglob("*") if p.is_file() and SEALED_SECRET.encode() in p.read_bytes()] if folder.exists() else []
    assert held == []
    assert os.path.isdir(folder)

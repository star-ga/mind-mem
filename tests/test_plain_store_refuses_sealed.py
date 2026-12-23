# Copyright 2026 STARGA, Inc.
"""The plain store never reads a sealed file as a file with no block, and the encrypted store finds an id in one.

``MarkdownBlockStore`` parsed the sealed bytes: ``get_all`` left the file out and ``get_by_id`` answered "not found". It
now refuses with ``passphrase_missing``. Inside the encrypted store it reads a sealed file through the decrypt path, so
a write door sees an id that another sealed file holds.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _sealed_workspace import PASSPHRASE, PLAIN_ID, SEALED_ID, SEALED_TOKEN, block, make_workspace, seal

from mind_mem.block_store import MarkdownBlockStore
from mind_mem.storage import get_block_store, iter_active_blocks
from mind_mem.storage.refusal import StoreRefused


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    made = make_workspace(tmp_path)
    seal(made)
    return made


@pytest.fixture
def no_key(ws: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    (ws / "mind-mem.json").write_text(json.dumps({"block_store": {"backend": "markdown"}}), encoding="utf-8")
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    return str(ws)


READS: dict[str, Callable[[str], Any]] = {
    "get_all": lambda ws: get_block_store(ws).get_all(),
    "get_by_id": lambda ws: get_block_store(ws).get_by_id(SEALED_ID),
    "search": lambda ws: get_block_store(ws).search(SEALED_TOKEN),
    "iter_active_blocks": lambda ws: list(iter_active_blocks(ws)),
}


@pytest.mark.parametrize("read", list(READS))
def test_with_no_key_a_read_of_a_sealed_file_refuses(no_key: str, read: str) -> None:
    with pytest.raises(StoreRefused) as refused:
        READS[read](no_key)
    assert refused.value.cause == "passphrase_missing"
    assert refused.value.workspace == no_key


def test_with_no_key_a_block_of_a_plain_file_before_it_is_still_found(no_key: str) -> None:
    found = get_block_store(no_key).get_by_id(PLAIN_ID)
    assert found is not None and found["_id"] == PLAIN_ID


def test_a_plain_workspace_reads_as_before_with_one_open_of_each_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import block_lookup

    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE", raising=False)
    made = make_workspace(tmp_path, backend="markdown")
    opened: list[str] = []
    real = block_lookup.open_text
    monkeypatch.setattr(block_lookup, "open_text", lambda path, **kw: opened.append(str(path)) or real(path, **kw))
    store = MarkdownBlockStore(str(made))
    assert sorted(b["_id"] for b in store.get_all()) == sorted([PLAIN_ID, SEALED_ID])
    assert sorted(opened) == sorted(store.list_blocks())


def test_a_create_sees_the_id_that_another_sealed_file_holds(ws: Path) -> None:
    """The id is in a file that the prefix does not name; a create looked only in readable files and wrote a second one."""
    from mind_mem.block_create import BlockExistsError, create_block
    from mind_mem.governance_gate import get_gate

    taken = "D-20260602-009"
    (ws / "decisions" / "ARCHIVE.md").write_text(block(taken, "held by another file"), encoding="utf-8")
    seal(ws, "decisions/ARCHIVE.md")
    store = get_block_store(str(ws))
    new = {"_id": taken, "Statement": "a second one", "Status": "active", "Date": "2026-06-02"}
    with get_gate(str(ws)).admit_proposal(proposal_id="SEED", content="[]", actor="test"), pytest.raises(BlockExistsError):
        create_block(store, new)
    assert [b["Statement"] for b in store.get_all() if b["_id"] == taken] == ["held by another file"]


def test_the_store_of_a_namespace_folder_reads_its_sealed_files_too(ws: Path) -> None:
    store = get_block_store(str(ws))
    beside = store.beside(str(ws))  # type: ignore[attr-defined]
    assert beside._inner.get_by_id(SEALED_ID)["_id"] == SEALED_ID
    assert beside._inner.read_sealed.__self__ is beside


def test_with_no_key_an_index_row_of_a_sealed_file_refuses_as_the_scan_leg_does(no_key: str) -> None:
    """The row is a plain copy from before the seal. The exit cannot check it, so it says why and does not drop it silently."""
    from mind_mem.search_exits import current_rows
    from mind_mem.storage.corpus_files import scan_reader

    source = "tasks/TASKS.md"
    with pytest.raises(StoreRefused) as scan:
        scan_reader(no_key)(str(Path(no_key) / source))
    with pytest.raises(StoreRefused) as leg:
        current_rows([{"_id": SEALED_ID, "file": source, "score": 1.0}], no_key)
    assert leg.value.cause == scan.value.cause == "passphrase_missing"

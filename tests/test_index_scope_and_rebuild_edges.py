# Copyright 2026 STARGA, Inc.
"""Edges of the rebuild, the per-query config read and the bind, each with one cell.

A full rebuild leaves one copy of each fact card. A config read outside a query
sees the file as it is now, after a query that kept an older read. One query
reads a workspace's config once through any name of it. A store block that
names a corpus file is not bound as a store block. Two workspaces in one query
keep their own backend. A bound row keeps no speaker or dialogue id that its
current block does not hold.
"""

from __future__ import annotations

import builtins
import json
import os
import sqlite3
from pathlib import Path

import pytest

from mind_mem import vector_row_source
from mind_mem.query_config_scope import config_scope, read_config

FACT_BLOCK = (
    "[DIA-D1-3]\nType: Decision\nStatement: I went to a support group yesterday and I started volunteering at the shelter\n"
    "Tags: EVENT, Caroline\nDate: 2023-05-07\nStatus: active\nDiaID: D1:3\n\n"
)


def _corpus(root: Path, text: str = FACT_BLOCK, config: dict | None = None) -> str:
    for folder in ("decisions", "tasks", "entities", "intelligence", "memory"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    (root / "decisions" / "DECISIONS.md").write_text(text, encoding="utf-8")
    (root / "mind-mem.json").write_text(json.dumps(config or {"block_store": {"backend": "markdown"}}), encoding="utf-8")
    return str(root)


def test_two_full_rebuilds_leave_one_copy_of_each_fact_card(tmp_path: Path) -> None:
    from mind_mem.sqlite_index import build_index

    ws = _corpus(tmp_path)
    build_index(ws, incremental=False)
    db = tmp_path / ".mind-mem-index" / "recall.db"
    with sqlite3.connect(db) as conn:
        first = conn.execute("SELECT COUNT(*) FROM blocks_fts_facts").fetchone()[0]
    build_index(ws, incremental=False)
    with sqlite3.connect(db) as conn:
        assert first > 0 and conn.execute("SELECT COUNT(*) FROM blocks_fts_facts").fetchone()[0] == first


def test_a_read_after_a_query_sees_the_file_as_it_is_now(tmp_path: Path) -> None:
    ws = _corpus(tmp_path, config={"v": 1})
    with config_scope():
        assert read_config(ws)[1] == {"v": 1}
    (tmp_path / "mind-mem.json").write_text(json.dumps({"v": 2}), encoding="utf-8")
    assert read_config(ws)[1] == {"v": 2}  # the scope ended: nothing is kept past it


def test_one_query_reads_the_config_once_through_any_name_of_the_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _corpus(tmp_path / "real", config={"v": 1})  # the file is written before the opens are counted
    link = tmp_path / "alias"
    link.symlink_to(Path(ws), target_is_directory=True)
    opens: list[str] = []
    real = builtins.open

    def counted(file, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if str(file).endswith("mind-mem.json"):
            opens.append(str(file))
        return real(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counted)
    with config_scope():
        assert read_config(ws)[1] == read_config(str(link))[1] == {"v": 1}
    assert len(opens) == 1, opens


def test_a_store_block_that_names_a_corpus_file_is_not_a_store_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import index_row_source, storage

    ws = _corpus(tmp_path, config={"block_store": {"backend": "postgres"}})
    blocks = [{"_id": "A", "file": "decisions/DECISIONS.md"}, {"_id": "B"}]
    monkeypatch.setattr(storage, "iter_blocks", lambda workspace, config=None: iter(blocks))
    assert [b["_id"] for b in index_row_source._store_blocks(ws)] == ["B"]


def test_two_workspaces_in_one_query_keep_their_own_backend(tmp_path: Path) -> None:
    from mind_mem.index_row_source import query_scope
    from mind_mem.index_serving import backend_in_query

    a = _corpus(tmp_path / "a", config={"block_store": {"backend": "markdown"}})
    b = _corpus(tmp_path / "b", config={"block_store": {"backend": "postgres"}})
    with query_scope():
        assert (backend_in_query(a), backend_in_query(b)) == ("markdown", "postgres")


def test_a_bound_row_keeps_no_speaker_or_dialogue_id_its_block_lacks(tmp_path: Path) -> None:
    from mind_mem.block_parser import parse_file
    from mind_mem.recall_vector import source_content_digest

    ws = _corpus(tmp_path, text="[D-20261201-001]\nType: Decision\nStatement: the crane plan\nStatus: active\n\n")
    block = parse_file(os.path.join(ws, "decisions", "DECISIONS.md"))[0]
    row = {"_id": block["_id"], "file": "decisions/DECISIONS.md", "_source_digest": source_content_digest(block)}
    row.update(score=0.9, speaker="StaleAnna", DiaID="D9:9")
    (bound,) = vector_row_source.bind_rows(ws, [row], "local")
    assert "speaker" not in bound and "DiaID" not in bound, bound

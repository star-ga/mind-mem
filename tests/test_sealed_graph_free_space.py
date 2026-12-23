"""Sealing a block leaves no byte of its graph rows in the free space of the graph file.

A row that changed while the graph file kept old bytes (``secure_delete`` off
when it was written) leaves its older value in free space of the page. A seal
deletes the block's rows with ``secure_delete`` on, which zeroes only the rows it
deletes, so the graph file is rebuilt after the delete and the old value goes.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from _sealed_graph_helpers import graph_files_holding, graph_workspace
from _sealed_workspace import PASSPHRASE

from mind_mem.block_store_encrypted import encrypt_workspace

STALE = "driftmarrowstale"  # an older value of the sealed block's edge


def test_an_older_value_of_a_sealed_row_in_free_space_is_gone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = graph_workspace(tmp_path, monkeypatch)
    db = ws / "memory" / "knowledge_graph.db"
    conn = sqlite3.connect(db)
    try:
        conn.execute("PRAGMA secure_delete = OFF")
        (rowid,) = conn.execute("SELECT rowid FROM edges WHERE source_block_id = 'T-20260601-001'").fetchone()
        with conn:  # the old value stays in the page's free space, as when the row changed with secure_delete off
            conn.execute("UPDATE edges SET metadata = ? WHERE rowid = ?", ('{"note":"' + STALE * 40 + '"}', rowid))
        with conn:
            conn.execute("UPDATE edges SET metadata = '{}' WHERE rowid = ?", (rowid,))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    assert graph_files_holding(ws, STALE)  # positive control: the old value is in free space
    encrypt_workspace(str(ws))
    assert graph_files_holding(ws, STALE) == []


def test_an_older_value_of_a_sealed_index_row_in_free_space_is_gone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from _sealed_purge_helpers import files_holding, indexed_workspace

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = indexed_workspace(tmp_path, monkeypatch)
    conn = sqlite3.connect(ws / ".mind-mem-index" / "recall.db")
    try:
        conn.execute("PRAGMA secure_delete = OFF")
        with conn:  # the old value stays in the page's free space, as when the row changed with secure_delete off
            conn.execute("UPDATE blocks SET tags = ? WHERE id = 'T-20260601-001'", (STALE * 40,))
        with conn:
            conn.execute("UPDATE blocks SET tags = '' WHERE id = 'T-20260601-001'")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    assert files_holding(ws, STALE)  # positive control
    encrypt_workspace(str(ws))
    assert files_holding(ws, STALE) == []

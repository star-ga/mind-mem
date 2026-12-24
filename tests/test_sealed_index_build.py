"""The recall index holds nothing that the parser read from a sealed file.

``recall.db`` is a plain SQLite file. A corpus file that carries the
ciphertext header is skipped by the builder: none of its rows stay in any
table, its ``file_state`` row stays so an unchanged sealed file is not
visited again, and the count of sealed files is stored in ``meta`` and
reported by the build summary and ``index_status``.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from _sealed_workspace import (
    PASSPHRASE,
    PLAIN_ID,
    PLAIN_TOKEN,
    SEALED_ID,
    SEALED_TOKEN,
    block,
    hits,
    make_workspace,
    rows_naming,
    seal,
    unseal,
)

from mind_mem.encryption import _MAGIC, EncryptionManager
from mind_mem.sqlite_index import build_index, index_status


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _meta(ws: Path, key: str) -> str | None:
    conn = sqlite3.connect(str(ws / ".mind-mem-index" / "recall.db"))
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


def test_a_header_only_file_writes_no_content_row(tmp_path: Path) -> None:
    """Text after the ciphertext header is never read as blocks.

    The file opens with the header and is followed by readable block text, so
    a parser that does not look at the header indexes it. The plain twin,
    the same text without the header, is the control.
    """
    ws = make_workspace(tmp_path)
    EncryptionManager(str(ws), PASSPHRASE)  # the keys are there: with none, the store refuses beside a sealed file
    (ws / "tasks" / "TASKS.md").write_bytes(_MAGIC + b"\n" + block(SEALED_ID, f"the {SEALED_TOKEN} task").encode("utf-8"))
    build_index(str(ws), incremental=False)
    assert rows_naming(ws, SEALED_ID) == {}
    assert hits(ws, SEALED_TOKEN) == []
    assert rows_naming(ws, PLAIN_ID)


def test_the_plain_twin_is_indexed(tmp_path: Path) -> None:
    ws = make_workspace(tmp_path)
    build_index(str(ws), incremental=False)
    assert rows_naming(ws, SEALED_ID)
    assert hits(ws, SEALED_TOKEN)


@pytest.mark.parametrize("incremental", [True, False])
def test_a_file_sealed_after_it_was_indexed_leaves_no_row(tmp_path: Path, incremental: bool) -> None:
    """Every table loses the rows of a file once it is sealed, vectors and access rows too."""
    ws = make_workspace(tmp_path)
    build_index(str(ws), incremental=False)
    conn = sqlite3.connect(str(ws / ".mind-mem-index" / "recall.db"))
    conn.execute("INSERT INTO block_vectors (id, embedding, model) VALUES (?, ?, 'm')", (SEALED_ID, b"\x00\x01"))
    conn.execute("INSERT INTO block_meta (id, keywords) VALUES (?, ?)", (SEALED_ID, SEALED_TOKEN))
    conn.commit()
    conn.close()
    assert rows_naming(ws, SEALED_ID)

    seal(ws)
    build_index(str(ws), incremental=incremental)

    assert rows_naming(ws, SEALED_ID) == {}
    assert rows_naming(ws, PLAIN_ID)


def test_the_sealed_count_is_stored_and_reported(tmp_path: Path) -> None:
    ws = make_workspace(tmp_path)
    seal(ws)
    summary = build_index(str(ws), incremental=False)
    assert summary["sealed_files"] == 1
    assert _meta(ws, "sealed_files") == "1"
    assert index_status(str(ws))["sealed_files"] == 1


def test_a_plain_workspace_reports_zero(tmp_path: Path) -> None:
    ws = make_workspace(tmp_path)
    assert build_index(str(ws), incremental=False)["sealed_files"] == 0
    assert index_status(str(ws))["sealed_files"] == 0


def test_an_unchanged_sealed_file_keeps_its_file_state_and_is_not_visited_again(tmp_path: Path) -> None:
    ws = make_workspace(tmp_path)
    seal(ws)
    build_index(str(ws), incremental=False)
    conn = sqlite3.connect(str(ws / ".mind-mem-index" / "recall.db"))
    try:
        paths = {r[0] for r in conn.execute("SELECT path FROM file_state")}
    finally:
        conn.close()
    assert "tasks/TASKS.md" in paths
    again = build_index(str(ws), incremental=True)
    assert again["files_indexed"] == 0
    assert again["sealed_files"] == 1


def test_the_way_back_sets_the_count_to_zero(tmp_path: Path) -> None:
    ws = make_workspace(tmp_path)
    seal(ws)
    build_index(str(ws), incremental=False)
    unseal(ws)
    summary = build_index(str(ws), incremental=True)
    assert summary["sealed_files"] == 0
    assert index_status(str(ws))["sealed_files"] == 0
    assert rows_naming(ws, SEALED_ID)


def test_with_no_passphrase_the_builder_refuses_and_writes_no_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.storage.refusal import StoreRefused

    ws = make_workspace(tmp_path)
    seal(ws)
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    with pytest.raises(StoreRefused) as info:  # an encrypted store with no passphrase starts nothing
        build_index(str(ws), incremental=False)
    assert info.value.cause == "passphrase_missing"
    assert not hits(ws, PLAIN_TOKEN) and not hits(ws, SEALED_TOKEN)

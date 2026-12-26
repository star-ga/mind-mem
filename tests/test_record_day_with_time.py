# Copyright 2026 STARGA, Inc.
"""A ``Date`` with a time behind it counts as that day in every date filter."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Iterator

import pytest

from mind_mem import sqlite_index
from mind_mem.block_parser import canonical_day
from mind_mem.init_workspace import init
from mind_mem.memory_index import _block_date
from mind_mem.recall import recall

DAY = "2026-03-15"
STAMPS = (
    f"{DAY}T10:00",
    f"{DAY}T10:00:30",
    f"{DAY}T10:00:30.250Z",
    f"{DAY}T23:59+02:00",
    f"{DAY}t00:00:00-0700",
    "2026/03/15T10:00Z",
    f"{DAY}T10",
    f"{DAY}T1000Z",
    f"{DAY}Z",
)
IDS = {f"D-20260301-{n:03d}" for n in range(1, len(STAMPS) + 1)}
BOUNDS = {"since": DAY, "until": DAY}
WORDS = ("harbor", "meadow", "violin", "granite", "lantern", "orchid", "copper", "saddle", "walnut")


@pytest.mark.parametrize("stamp", STAMPS)
def test_the_day_of_a_stamp_with_a_time(stamp: str) -> None:
    assert canonical_day(stamp) == DAY


@pytest.mark.parametrize("text", (f"{DAY}T", f"{DAY}T10am", f"{DAY}Zoo", f"{DAY}Tomorrow", f"{DAY}9", "12026-03-15", f"{DAY}_1"))
def test_a_day_with_other_text_stuck_to_it_stays_undated(text: str) -> None:
    assert canonical_day(text) == ""


def _workspace(tmp_path: Path, backend: str) -> str:
    root = str(tmp_path / backend)
    init(root)
    text = "".join(
        f"[D-20260301-{n:03d}]\nDate: {stamp}\nStatus: active\nStatement: zebra {WORDS[n - 1]}\n\n" for n, stamp in enumerate(STAMPS, 1)
    )
    Path(root, "decisions/DECISIONS.md").write_text(text, encoding="utf-8")
    path = Path(root, "mind-mem.json")
    config = {**json.loads(path.read_text(encoding="utf-8")), "recall": {"backend": backend, "knee_cutoff": False}}
    path.write_text(json.dumps(config), encoding="utf-8")
    if backend == "sqlite":
        sqlite_index.build_index(root)
    return root


def _ids(hits: list[dict[str, Any]]) -> set[str]:
    return {h["_id"] for h in hits}


@pytest.mark.parametrize("backend", ("scan", "sqlite"))
def test_a_filtered_search_of_files_finds_the_stamped_day(tmp_path: Path, backend: str) -> None:
    root = _workspace(tmp_path, backend)
    assert _ids(recall(root, "zebra", limit=20, **BOUNDS)) == IDS


def test_an_index_of_an_earlier_release_learns_the_day_at_the_next_build(tmp_path: Path) -> None:
    root = _workspace(tmp_path, "sqlite")
    db = sqlite3.connect(sqlite_index._db_path(root))
    with db:  # the rows as the earlier parser left them
        db.execute("UPDATE blocks SET date = ''")
        db.execute("PRAGMA user_version = 0")
    db.close()
    sqlite_index.build_index(root)
    assert _ids(recall(root, "zebra", limit=20, **BOUNDS)) == IDS


@pytest.mark.parametrize("held", ["", "{", "[1]"])
def test_a_row_with_no_record_does_not_stop_the_repair_of_the_days(tmp_path: Path, held: str) -> None:
    root = _workspace(tmp_path, "sqlite")
    db = sqlite3.connect(sqlite_index._db_path(root))
    with db:
        db.execute("UPDATE blocks SET date = ''")
        db.execute("UPDATE blocks SET json_blob = ? WHERE id = 'D-20260301-001'", (held,))
        db.execute("PRAGMA user_version = 0")
    db.close()
    sqlite_index.build_index(root)
    with sqlite3.connect(sqlite_index._db_path(root)) as db:
        assert db.execute("SELECT count(*) FROM blocks WHERE date = ?", (DAY,)).fetchone()[0] >= len(IDS) - 1


@pytest.mark.parametrize("stamp", STAMPS)
def test_the_index_page_dates_a_block_by_the_same_rule(stamp: str) -> None:
    assert _block_date({"_id": "D-20250101-001", "Date": stamp}) == DAY


@pytest.fixture
def database(tmp_path: Path) -> Iterator[tuple[str, Any]]:
    psycopg = pytest.importorskip("psycopg")
    dsn = os.environ.get("MIND_MEM_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set: no live Postgres available")
    from mind_mem.block_store_postgres import PostgresBlockStore

    schema = f"mm_day_{uuid.uuid4().hex[:12]}"
    root = tmp_path / "pgws"
    root.mkdir()
    config = {"block_store": {"backend": "postgres", "dsn": dsn, "schema": schema}}
    (root / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    store = PostgresBlockStore(dsn=dsn, schema=schema, workspace=str(root))
    store._ensure_schema()
    try:
        yield str(root), store
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        store.close()


def test_a_filtered_search_of_a_database_finds_the_stamped_day(database: tuple[str, Any]) -> None:
    from mind_mem.block_store_postgres import _block_to_row, _sql

    root, store = database
    blocks = [
        {"_id": f"D-20260301-{n:03d}", "_source_file": "decisions/DECISIONS.md", "Date": s, "Status": "active", "Statement": "zebra"}
        for n, s in enumerate(STAMPS, 1)
    ]
    with store._get_pool().connection() as conn, conn.cursor() as cur:
        insert = "INSERT INTO {s}.blocks (id, file_path, content, metadata, active) VALUES (%s, %s, %s, %s::jsonb, TRUE)"
        cur.executemany(_sql(store._schema, insert), [_block_to_row(b) for b in blocks])
    assert _ids(recall(root, "zebra", limit=20, **BOUNDS)) == IDS

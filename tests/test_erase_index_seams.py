# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" and "canary" fixtures are the arguments of each test)
"""The SQLite index refuses a tombstoned block at every seam that admits by id.

The shared admission predicate refuses a tombstone ahead of the release set.
The index has its own admission seams: ``_admit_ids`` (which rows go to the
searchable table, supersede edges, chain heads, graph neighbours),
``index_serving.released_withheld_rows`` (released ids pulled back from the withheld table)
and ``_indexed_block_counts`` (the served block count). Each must refuse a
tombstone even when a release decision names it, or the sqlite backend and the
recall CLI serve erased text.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest
from test_erase_reaches_derived_blocks import D1, D2, DERIVED_MARKERS, E, M, canary, erase, release  # noqa: F401
from test_read_surface_acl_tools import ws  # noqa: F401

TOMBSTONED = (D1, D2, E, M)


def _sqlite_backend(root: Path) -> None:
    path = root / "mind-mem.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("recall", {})["backend"] = "sqlite"
    path.write_text(json.dumps(config), encoding="utf-8")


def _erase_release_reindex(root: Path) -> None:
    from mind_mem import sqlite_index

    assert '"status": "deleted"' in erase(root)
    release(root, D1)
    sqlite_index.build_index(str(root), incremental=False)


def _cli(root: Path, query: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> str:
    from mind_mem import _recall_core

    monkeypatch.setattr(sys, "argv", ["mind-mem-recall", "--workspace", str(root), "--query", query, "--json", "--backend", "sqlite"])
    _recall_core.main()
    return capsys.readouterr().out


def test_the_sqlite_backend_and_the_recall_cli_serve_the_canary_before_the_erase(
    canary: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mind_mem import sqlite_index

    _sqlite_backend(canary)
    sqlite_index.build_index(str(canary), incremental=False)
    assert [hit["_id"] for hit in sqlite_index.query_index(str(canary), "zqD6DONEcanary")] == [D1], "positive control"
    assert D1 in _cli(canary, "zqD6DONEcanary", monkeypatch, capsys), "positive control: the CLI serves D1"


def test_a_release_naming_a_tombstoned_block_does_not_readmit_it_through_the_index(
    canary: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mind_mem import sqlite_index

    _sqlite_backend(canary)
    _erase_release_reindex(canary)
    for marker in sorted(DERIVED_MARKERS):
        assert sqlite_index.query_index(str(canary), f"{marker}canary") == [], f"the index served {marker}"
        assert marker not in _cli(canary, f"{marker}canary", monkeypatch, capsys), f"the recall CLI served {marker}"


def test_admit_ids_refuses_a_tombstone_that_a_release_names() -> None:
    from mind_mem.sqlite_index import _admit_ids

    pairs = [(D1, "tombstoned"), (D2, " Tombstoned "), ("D-OK", "active"), ("D-REL", "pending")]
    assert _admit_ids(pairs, releases=frozenset({D1, D2, "D-REL"})) == {"D-OK", "D-REL"}
    assert _admit_ids([(D1, "tombstoned")], releases=frozenset({D1})) == set()


def test_the_released_withheld_rows_skip_a_tombstoned_block(canary: Path) -> None:
    from mind_mem import index_serving, sqlite_index

    _erase_release_reindex(canary)
    with sqlite3.connect(sqlite_index._db_path(str(canary))) as conn:
        conn.row_factory = sqlite3.Row
        rows = index_serving.released_withheld_rows(conn, str(canary), "zqD6DONEcanary", weights=sqlite_index._bm25_weights(), limit=10)
        status = conn.execute("SELECT status FROM blocks WHERE id = ?", (D1,)).fetchone()["status"]
        parked = conn.execute("SELECT COUNT(*) FROM blocks_fts_withheld WHERE block_id = ?", (D1,)).fetchone()[0]
    assert status == "tombstoned" and parked == 1, "the tombstone must be indexed in the withheld table, not the searchable one"
    assert [row["id"] for row in rows] == [], "a released tombstone came back from the withheld table"


def test_the_served_block_count_does_not_count_a_released_tombstone(canary: Path) -> None:
    from mind_mem import sqlite_index

    def counts() -> tuple[int, int]:
        sqlite_index.build_index(str(canary), incremental=False)
        with sqlite3.connect(sqlite_index._db_path(str(canary))) as conn:
            conn.row_factory = sqlite3.Row
            return sqlite_index._indexed_block_counts(conn, str(canary))

    assert '"status": "deleted"' in erase(canary)
    before = counts()
    release(canary, D1)
    after = counts()
    assert after == (before[0] + 1, before[1]), f"the release decision is one more served block, the tombstone none ({before=}, {after=})"


def test_the_strongest_released_live_rows_fill_the_window(tmp_path: Path) -> None:
    from mind_mem import index_serving, sqlite_index
    from mind_mem.block_store import _render_block
    from mind_mem.init_workspace import init

    term, root = "zqordwindow", tmp_path / "window"
    root.mkdir()
    init(str(root))
    ids = [f"INBOX-20260101-{n:03d}" for n in range(1, 31)]  # weaker with each id: fewer terms, more filler
    blocks = [
        {"_id": bid, "Statement": " ".join([term] * (30 - i) + [f"filler{j}" for j in range(i * 3)]), "Date": "2026-01-01", "Type": "inbox",
         "Status": "tombstoned" if i < 2 else "pending"}
        for i, bid in enumerate(ids)
    ]  # fmt: skip
    (root / "memory" / "INBOX.md").write_text("\n".join(_render_block(block) for block in blocks), encoding="utf-8")
    sqlite_index.build_index(str(root), incremental=False)
    decision = {
        "_id": "D-20260102-001",
        "Statement": "Release approved.",
        "Date": "2026-01-02",
        "Status": "active",
        "Type": "decision",
        "Releases": ids,
    }
    (root / "decisions" / "DECISIONS.md").write_text(_render_block(decision), encoding="utf-8")
    with sqlite3.connect(sqlite_index._db_path(str(root))) as conn:
        conn.row_factory = sqlite3.Row
        parked = conn.execute("SELECT COUNT(*) FROM blocks_fts_withheld").fetchone()[0]
        rows = index_serving.released_withheld_rows(conn, str(root), term, weights=sqlite_index._bm25_weights(), limit=3)
    assert parked >= 30, f"positive control: every released row waits in the withheld table ({parked})"
    assert [row["id"] for row in rows] == ids[2:5], "the window held weaker rows or a tombstone, not the strongest live rows"
    narrow = [hit["_id"] for hit in sqlite_index.query_index(str(root), term, limit=3, rerank=False, retrieve_wide_k=3)]
    assert ids[2] in narrow and not set(narrow) & set(ids[:2]), f"a narrow window lost the strongest live row ({narrow})"

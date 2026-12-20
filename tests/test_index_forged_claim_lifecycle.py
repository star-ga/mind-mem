# Copyright 2026 STARGA, Inc.
"""An index row with a forged source claim lends no lifecycle or status to the reply.

A ``blocks`` row that claims the shared namespace while its full-text row holds
root text is a row whose claim and text disagree. On a fresh index the indexed
leg withholds it; once a corpus write makes the index stale, the scan leg
serves the query from the current files, so each row names its real source with
that source's lifecycle.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from mind_mem.sqlite_index import _db_path, build_index, close_all_conn_managers
from tests.test_mcp_content_lifecycle import _mcp_indexed_recall, _workspace


def test_mcp_stale_index_cannot_borrow_namespace_lifecycle_or_revoked_status(tmp_path: Path, monkeypatch) -> None:
    workspace = _workspace(tmp_path)
    shared = Path(workspace) / "shared" / "decisions"
    shared.mkdir(parents=True)
    shared.joinpath("DECISIONS.md").write_text(
        "[D-20260901-001]\nStatus: active\nStatement: orchid shared duplicate\nContentCategory: status\nContentValidFrom: 2026-09-01\n\n",
        encoding="utf-8",
    )
    build_index(workspace)

    # Simulate an old index carrying a source claim from the shared namespace.
    # The FTS content remains the original root row, so the claimed source does
    # not hold the matched text: the indexed leg withholds the row and never
    # serves it under the shared claim or with the shared lifecycle.
    with sqlite3.connect(_db_path(workspace)) as conn:
        conn.execute(
            "UPDATE blocks SET file = ? WHERE id = ?",
            ("shared/decisions/DECISIONS.md", "D-20260901-001"),
        )
        conn.commit()
    close_all_conn_managers()

    by_id = {row["_id"]: row for row in _mcp_indexed_recall(workspace, monkeypatch)["results"]}
    assert "D-20260901-001" not in by_id
    assert "D-20260901-002" in by_id

    # A corpus write makes the index stale, so the scan leg serves the query
    # from the current files: the row names its real source with that source's
    # lifecycle, and a block revoked since the build is not served.
    corpus = Path(workspace) / "decisions/DECISIONS.md"
    corpus.write_text(
        corpus.read_text(encoding="utf-8").replace("[D-20260901-004]\nStatus: active", "[D-20260901-004]\nStatus: revoked"),
        encoding="utf-8",
    )

    envelope = _mcp_indexed_recall(workspace, monkeypatch)
    by_id = {row["_id"]: row for row in envelope["results"]}

    assert by_id["D-20260901-001"]["file"] == "decisions/DECISIONS.md"
    assert by_id["D-20260901-001"]["validity"]["content_lifecycle"]["state"] == "stale"
    assert "D-20260901-004" not in by_id
    assert "D-20260901-002" in by_id

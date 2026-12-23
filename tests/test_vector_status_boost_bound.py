# Copyright 2026 STARGA, Inc.
"""The status boost of the local vector index comes from the current block, never the row.

A row of the local index keeps the status that its block had at the build. The
search ranks the rows with no status boost, binds them to their current blocks
until no row left could still enter the first ``limit``, and only then boosts
each one by its current block's status (1.2 active, 1.1 an open task).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from test_vector_rows_bound import _build, _configure, _edit_row, _fixed_embedder, _search  # noqa: F401
from test_vector_rows_serve_current_text import DEC, OLD, _block

from mind_mem import vector_row_source
from mind_mem.init_workspace import init


def _workspace(tmp_path: Path) -> str:
    ws = str(tmp_path / "ws")
    init(ws)
    _configure(ws, "local index")
    (Path(ws) / DEC).write_text(_block("D-20261201-001", f"the {OLD} crane plan"), encoding="utf-8")
    _build(ws, "local index")
    return ws


@pytest.mark.parametrize("row_status", ["superseded", "active", ["active", "superseded"]])
def test_the_score_of_an_active_block_is_boosted_whatever_its_row_says(tmp_path: Path, row_status) -> None:  # noqa: ANN001
    ws = _workspace(tmp_path)
    before = _search(ws, OLD)[0]["score"]
    _edit_row(ws, "local index", lambda row: row.update(status=row_status))
    assert _search(ws, OLD)[0]["score"] == before  # a list status does not raise, and the row decides nothing


def test_a_superseded_block_whose_row_says_active_gets_no_boost(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    boosted = _search(ws, OLD)[0]["score"]
    path = Path(ws) / DEC
    path.write_text(path.read_text(encoding="utf-8").replace("Status: active", "Status: superseded"), encoding="utf-8")
    _edit_row(ws, "local index", lambda row: row.update(source_digest=_digest(ws)))  # the row is current but for its status
    assert _search(ws, OLD)[0]["score"] == round(boosted / 1.2, 4)


def _digest(ws: str) -> str:
    from mind_mem.block_parser import parse_file
    from mind_mem.recall_vector import source_content_digest

    return source_content_digest(parse_file(str(Path(ws) / DEC))[0])


def _rows(scores: list[float]) -> list[dict]:
    return [{"_id": f"D-{n}", "score": s, "status": "?"} for n, s in enumerate(scores)]


def _bound_as(monkeypatch: pytest.MonkeyPatch, current: dict[str, str], binds: list[str]) -> None:
    def bind(workspace, rows, leg, sources=None, *, active_only=False):  # noqa: ANN001, ANN202
        binds.extend(row["_id"] for row in rows)
        return [{**row, "status": current[row["_id"]]} for row in rows]

    monkeypatch.setattr(vector_row_source, "bind_rows", bind)


def _reference(rows: list[dict], current: dict[str, str], limit: int) -> list[str]:
    from mind_mem.recall_vector import _status_boost

    boosted = [(round(r["score"] * _status_boost(current[r["_id"]]), 4), n, r["_id"]) for n, r in enumerate(rows)]
    return [bid for _s, _n, bid in sorted(boosted, key=lambda t: (-t[0], t[1]))[:limit]]


def test_a_row_below_the_edge_that_its_boost_lifts_in_is_bound_and_served(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.recall_vector import _status_boost

    rows = _rows([0.60, 0.55, 0.52, 0.30])
    current = {"D-0": "superseded", "D-1": "superseded", "D-2": "active", "D-3": "active"}
    binds: list[str] = []
    _bound_as(monkeypatch, current, binds)
    got = [r["_id"] for r in vector_row_source.bind_boosted("ws", rows, 2, "local", _status_boost, 1.2, active_only=False)]
    assert got == _reference(rows, current, 2) == ["D-2", "D-0"]  # 0.52 x 1.2 passes 0.60
    assert "D-3" not in binds  # 0.30 x 1.2 cannot reach the second score: it is never read


def test_a_row_whose_boosted_score_ties_the_edge_is_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.recall_vector import _status_boost

    rows = _rows([0.60, 0.50, 0.40])
    current = {"D-0": "superseded", "D-1": "active", "D-2": "active"}
    binds: list[str] = []
    _bound_as(monkeypatch, current, binds)
    got = [r["_id"] for r in vector_row_source.bind_boosted("ws", rows, 1, "local", _status_boost, 1.2, active_only=False)]
    assert binds[:2] == ["D-0", "D-1"]  # 0.50 x 1.2 equals the edge 0.60: it could still enter, so it is bound
    assert got == _reference(rows, current, 1) and "D-2" not in binds

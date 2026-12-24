# Copyright 2026 STARGA, Inc.
"""The status of the current block decides ``active_only``; the sqlite-vec tail ranks and binds every row.

An index row whose own status was edited to ``superseded`` while its block is
active is still served with ``active_only`` through every door: the row status
decides nothing. Past the ``vec0`` k limit, every row not seen yet is ranked
by its L2 distance, nearest first, in chunks that drop no id, and bound page
after page until the limit is met, with the caller's ``active_only``. A bound
row serves the speaker and dialogue id of its block, and a row that is left
out because its block is not active is not counted as withheld. A remote row
marked active whose block is superseded is not served with ``active_only``.
"""

from __future__ import annotations

import random
import struct
from pathlib import Path

import pytest
from test_remote_vector_admission import _install_pinecone, _install_qdrant
from test_remote_vector_admission import _workspace as _remote_workspace
from test_vector_rows_bound import _build, _configure, _edit_row, _fixed_embedder  # noqa: F401
from test_vector_rows_bound_doors import DOORS, _door
from test_vector_rows_serve_current_text import DEC, FORMS, OLD, _block

from mind_mem import vector_row_source
from mind_mem.init_workspace import init

sqlite_vec = pytest.importorskip("sqlite_vec")


@pytest.mark.parametrize("door", DOORS)
@pytest.mark.parametrize("form", FORMS)
def test_an_active_block_whose_row_says_superseded_is_served_with_active_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, door: str
) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    _configure(ws, form)
    (Path(ws) / DEC).write_text(
        _block("D-20261201-001", f"the {OLD} crane plan") + _block("D-20261201-002", "the harbour plan"), encoding="utf-8"
    )
    _build(ws, form)
    _edit_row(ws, form, lambda row: row.update(status="superseded"))
    hits = _door(door, ws, OLD, monkeypatch, active_only=True)
    served = [h for h in hits if h.get("_id") == "D-20261201-001"]
    assert served and all(h["status"] == "active" for h in served), hits


# --- the sqlite-vec tail, on a real vec0 table -------------------------------------------------------


def _vector(position: int) -> bytes:
    return struct.pack("2f", 1.0, position / 1000.0)  # L2 to the query is position / 1000; cosine differs


QUERY = struct.pack("2f", 1.0, 0.0)


def _table(count: int) -> tuple[object, dict[str, dict]]:
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.execute("CREATE VIRTUAL TABLE vec_blocks USING vec0(block_id TEXT PRIMARY KEY, embedding FLOAT[2])")
    order = list(range(count))
    random.Random(7).shuffle(order)  # the stored order is not the distance order
    for position in order:
        conn.execute("INSERT INTO vec_blocks(block_id, embedding) VALUES (?, ?)", (_id(position), _vector(position)))
    meta = {_id(p): {"file": DEC, "line": p, "status": "active", "source_digest": "d" * 64, "excerpt": ""} for p in range(count)}
    return conn, meta


def _id(position: int) -> str:
    return f"D-{position:05d}"


def _binder(monkeypatch: pytest.MonkeyPatch, binds: set[str], current: dict[str, str] | None = None) -> list[bool]:
    """Bind the rows whose id is in *binds*; *current* gives a block status other than active."""
    calls: list[bool] = []

    def bind(workspace, rows, leg, sources=None, *, active_only=False):  # type: ignore[no-untyped-def]
        calls.append(active_only)
        kept = [r for r in rows if r["_id"] in binds]
        return [r for r in kept if not active_only or (current or {}).get(r["_id"], "active") == "active"]

    monkeypatch.setattr(vector_row_source, "bind_rows", bind)
    return calls


def _ids(rows: list[dict]) -> list[str]:
    return [r["_id"] for r in rows]


def test_the_first_k_is_capped_at_the_vec0_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    conn, meta = _table(4300)
    _binder(monkeypatch, set(meta))
    hits = vector_row_source.nearest_bound("ws", conn, QUERY, meta, 4200, 4200, False)
    assert _ids(hits) == [_id(p) for p in range(4200)]


def test_the_tail_ranks_every_row_and_binds_without_active_only(monkeypatch: pytest.MonkeyPatch) -> None:
    conn, meta = _table(4304)
    late = {_id(p) for p in range(4297, 4304)}
    for block_id in late:
        meta[block_id]["status"] = "superseded"  # the row status decides nothing
    calls = _binder(monkeypatch, late, {b: "superseded" for b in late})
    hits = vector_row_source.nearest_bound("ws", conn, QUERY, meta, 5, 5, False)
    assert _ids(hits) == [_id(p) for p in range(4297, 4302)]
    assert calls and not any(calls)


def test_the_tail_drops_no_id_of_a_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    conn, meta = _table(4796)
    _binder(monkeypatch, {_id(p) for p in range(4096, 4796)})
    hits = vector_row_source.nearest_bound("ws", conn, QUERY, meta, 700, 700, False)
    assert _ids(hits) == [_id(p) for p in range(4096, 4796)]


def test_the_tail_serves_the_nearest_rows_first_with_the_l2_score(monkeypatch: pytest.MonkeyPatch) -> None:
    conn, meta = _table(4400)
    _binder(monkeypatch, {_id(p) for p in range(4096, 4400)})
    hits = vector_row_source.nearest_bound("ws", conn, QUERY, meta, 2, 2, False)
    assert _ids(hits) == [_id(4096), _id(4097)]
    assert [h["score"] for h in hits] == [round(1.0 - (p / 1000.0) / 2.0, 4) for p in (4096, 4097)]


def test_the_tail_binds_past_its_first_page(monkeypatch: pytest.MonkeyPatch) -> None:
    conn, meta = _table(4400)
    _binder(monkeypatch, {_id(p) for p in range(4098, 4400)})  # the 2 nearest tail rows are withheld
    hits = vector_row_source.nearest_bound("ws", conn, QUERY, meta, 2, 2, False)
    assert _ids(hits) == [_id(4098), _id(4099)]


def test_a_search_inside_the_k_limit_is_cut_at_the_limit_with_the_l2_score(monkeypatch: pytest.MonkeyPatch) -> None:
    conn, meta = _table(40)
    _binder(monkeypatch, set(meta))
    hits = vector_row_source.nearest_bound("ws", conn, QUERY, meta, 2, 40, True)
    assert _ids(hits) == [_id(0), _id(1)]
    assert [h["score"] for h in hits] == [1.0, round(1.0 - 0.001 / 2.0, 4)]


# --- one bound row -----------------------------------------------------------------------------------


def _one_block(tmp_path: Path, text: str) -> tuple[str, dict]:
    from mind_mem.content_lifecycle import live_content_blocks
    from mind_mem.recall_vector import source_content_digest

    ws = str(tmp_path / "ws")
    init(ws)
    (Path(ws) / DEC).write_text(text, encoding="utf-8")
    current = next(b for b in live_content_blocks(ws, blocks=[{"_id": "", "file": DEC}]).values() if b["_id"] == "D-20261201-001")
    return ws, {"_id": "D-20261201-001", "file": DEC, "excerpt": "x", "status": "active", "_source_digest": source_content_digest(current)}


SPOKEN = "[D-20261201-001]\nType: Decision\nStatement: the crane plan\nSpeaker: Anna\nDiaID: D1:3\nDate: 2026-12-01\nStatus: active\n\n"


def test_a_bound_row_serves_the_speaker_and_dialogue_id_of_its_block(tmp_path: Path) -> None:
    ws, row = _one_block(tmp_path, SPOKEN)
    bound = vector_row_source.bind_rows(ws, [{**row, "speaker": "zebrafinch", "DiaID": "zebradia"}], "local")
    assert [(b["speaker"], b["DiaID"]) for b in bound] == [("Anna", "D1:3")]


def test_a_row_without_speaker_or_dialogue_id_gets_neither(tmp_path: Path) -> None:
    ws, row = _one_block(tmp_path, SPOKEN)
    bound = vector_row_source.bind_rows(ws, [row], "local")
    assert len(bound) == 1 and "speaker" not in bound[0] and "DiaID" not in bound[0]


def test_a_row_left_out_by_active_only_is_not_counted_as_withheld(tmp_path: Path) -> None:
    ws, row = _one_block(tmp_path, _block("D-20261201-001", "the crane plan").replace("Status: active", "Status: superseded"))
    before = vector_row_source.withheld_count(ws)
    assert vector_row_source.bind_rows(ws, [row], "local", active_only=True) == []
    assert vector_row_source.withheld_count(ws) == before
    assert len(vector_row_source.bind_rows(ws, [row], "local")) == 1  # it binds: only active_only leaves it out


@pytest.mark.parametrize("provider", ["qdrant", "pinecone"])
def test_a_remote_row_marked_active_whose_block_is_superseded_is_not_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    from mind_mem.recall_vector import VectorBackend

    workspace, payload = _remote_workspace(tmp_path, status="superseded", provider=provider)
    assert payload["status"] == "active"
    (_install_qdrant if provider == "qdrant" else _install_pinecone)(monkeypatch, payload)
    monkeypatch.setattr(VectorBackend, "embed", lambda self, texts: [[0.1, 0.2] for _ in texts])
    backend = VectorBackend({"backend": "vector", "provider": provider})
    assert [h["_id"] for h in backend.search(str(workspace), "canonical source", 10)] == ["D-REMOTE-1"]
    assert list(backend.search(str(workspace), "canonical source", 10, active_only=True)) == []

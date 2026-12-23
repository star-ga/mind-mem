# Copyright 2026 STARGA, Inc.
"""``search_exits.current_rows``: which rows of an index leg are shown, with which fields, and what an error does."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _search_exits import BACKENDS, DECISIONS, DER, KEPT, NEW, OTHER, QUERY, SRC, TEXT, blk, make, shown

from mind_mem import _recall_core, content_lifecycle, recall_vector, search_exits, sqlite_index
from mind_mem.block_store import BlockStoreError
from mind_mem.hybrid_recall import HybridBackend, RecallResults
from mind_mem.recall import recall
from mind_mem.recall_vector import VectorBackend
from mind_mem.search_exits import current_rows


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch, "sqlite")


def _row(block_id: str = SRC, file: str = DECISIONS, **fields: Any) -> dict[str, Any]:
    return {"_id": block_id, "type": "old", "score": 0.5, "excerpt": "OLD", "file": file, "line": 99, "status": "active", **fields}


def _corpus(ws: str, text: str, file: str = DECISIONS) -> None:
    path = Path(ws, file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_each_copied_field_comes_from_the_block_and_each_field_of_the_leg_stays(ws) -> None:
    _corpus(ws, blk(SRC, "DiaID: D9:9", "Lifecycle: durable").replace("2026-01-01", "2026-02-02"))
    row = _row(speaker="Old", tags="OLD", Date="2026-01-01", DiaID="D1:1", Lifecycle="old", Purpose="OLD", via_graph=True, _fact_boost=True)
    before = json.dumps(row)
    assert current_rows([row], ws) == [
        {
            "_id": SRC,
            "type": "decision",
            "score": 0.5,
            "excerpt": f"{QUERY} {TEXT[SRC]}",
            "file": DECISIONS,
            "line": 1,
            "status": "active",
            "speaker": TEXT[SRC],
            "tags": f"PLAN, {TEXT[SRC]}",
            "Date": "2026-02-02",
            "DiaID": "D9:9",
            "Lifecycle": "durable",
            "via_graph": True,
            "_fact_boost": True,
        }
    ], "the block has no Purpose now, so the old one is not shown"
    assert json.dumps(row) == before, "the row of the caller is not changed"


@pytest.mark.parametrize("file", ["?", "", "../outside.md", "/etc/passwd", "decisions/ABSENT.md", "tasks/TASKS.md"])
def test_a_row_whose_file_does_not_hold_the_block_is_dropped(ws, file) -> None:
    assert [r["_id"] for r in current_rows([_row(file=file), _row(KEPT)], ws)] == [KEPT]


def test_a_block_is_bound_to_its_own_file_and_not_to_its_id(ws) -> None:
    shared = "shared/decisions/DECISIONS.md"
    _corpus(ws, blk(SRC).replace("active", "quarantined"))
    _corpus(ws, blk(SRC).replace(TEXT[SRC], NEW), shared)
    kept = current_rows([_row(), _row(file=shared)], ws)
    assert [(r["file"], NEW in r["excerpt"]) for r in kept] == [(shared, True)]


def test_the_statuses_of_the_call_admit_and_a_quarantined_row_stays_out(ws) -> None:
    _corpus(ws, blk(SRC).replace("active", "pending") + blk(DER).replace("active", "quarantined"))
    rows = [_row(SRC), _row(DER)]
    assert current_rows(rows, ws) == []
    assert [r["_id"] for r in current_rows(rows, ws, allow=frozenset({"pending"}))] == [SRC]


def test_an_active_release_decision_admits_and_its_revocation_withholds(ws) -> None:
    imported, file = "IMP-20260101-001", "memory/IMPORTED.md"
    _corpus(ws, blk(SRC).replace(SRC, imported).replace("active", "quarantined"), file)
    decision = blk(KEPT, f"Releases: {imported}")
    _corpus(ws, decision)
    assert [r["_id"] for r in current_rows([_row(imported, file)], ws)] == [imported]
    _corpus(ws, decision.replace("active", "revoked"))
    assert current_rows([_row(imported, file)], ws) == []


def test_a_revoked_credential_is_dropped(ws) -> None:
    config = Path(ws, "mind-mem.json")
    gate = {"enabled": True, "content_categories": {"enabled": True, "ttl_days": {"infra": 30, "status": 30}}}
    config.write_text(json.dumps({**json.loads(config.read_text(encoding="utf-8")), "recall": {"validity_gate": gate}}), encoding="utf-8")
    _corpus(ws, blk(SRC, "ContentCategory: credential").replace("active", "revoked") + blk(KEPT, "ContentCategory: credential"))
    assert [r["_id"] for r in current_rows([_row(SRC), _row(KEPT)], ws)] == [KEPT]


def test_an_error_withholds_the_rows_of_its_source_only(ws, monkeypatch) -> None:
    real = content_lifecycle.live_content_blocks

    def fails(workspace: str, *, blocks: list[dict[str, Any]] | None = None, **kwargs: Any) -> Any:
        if blocks and blocks[0].get("file") == DECISIONS:
            raise RuntimeError("the source cannot be read")
        return real(workspace, blocks=blocks, **kwargs)

    monkeypatch.setattr(content_lifecycle, "live_content_blocks", fails)
    told: list[dict[str, Any]] = []
    monkeypatch.setattr(search_exits._log, "warning", lambda event, **fields: told.append({"event": event, **fields}))
    assert [r["_id"] for r in current_rows([_row(), _row(OTHER, "tasks/TASKS.md")], ws)] == [OTHER]
    assert told == [{"event": "search_exit_source_withheld", "source": DECISIONS, "rows": 1, "error_type": "RuntimeError"}]


def test_a_refusal_of_the_store_is_raised_and_never_an_empty_answer(ws, monkeypatch) -> None:
    def refuses(*_a: Any, **_k: Any) -> Any:
        raise BlockStoreError("the store does not start")

    monkeypatch.setattr(content_lifecycle, "live_content_blocks", refuses)
    with pytest.raises(BlockStoreError):
        current_rows([_row()], ws)


def test_the_degradation_marker_of_a_leg_is_kept(ws) -> None:
    rows = RecallResults([_row(), _row("D-20260101-999")])
    rows.degraded = {"leg": "vector", "reason": "status_absent"}
    kept = current_rows(rows, ws)
    assert [r["_id"] for r in kept] == [SRC] and getattr(kept, "degraded", None) == rows.degraded


def test_checked_rows_are_kept_and_cost_no_read(ws, monkeypatch) -> None:
    rows = [_row(), _row(KEPT)]
    monkeypatch.setattr(content_lifecycle, "live_content_blocks", lambda *_a, **_k: pytest.fail("a checked row was read again"))
    assert current_rows(rows, ws, checked=rows) is rows
    assert current_rows([], ws) == []


def test_a_block_pulled_out_of_the_index_after_the_fusion_is_checked_too(tmp_path, monkeypatch) -> None:
    """The live head of a supersede chain comes from the index when no leg found it."""
    root = make(tmp_path, monkeypatch, "hybrid")
    head = blk(KEPT, f"Supersedes: {SRC}").replace(QUERY, "unrelated")
    _corpus(root, blk(SRC) + head)
    sqlite_index.build_index(root)
    VectorBackend(BACKENDS["hybrid"]).index(root)
    monkeypatch.setattr(recall_vector, "search_batch", lambda *_a, **_k: [])  # the dense leg finds nothing
    search = HybridBackend(BACKENDS["hybrid"]).search
    assert TEXT[KEPT] in shown(search(QUERY, root))[KEPT]
    _corpus(root, blk(SRC) + head.replace("Status: active", "Status: quarantined"))
    assert set(shown(search(QUERY, root))) == {SRC, OTHER}


def test_the_dense_leg_without_a_batch_door_is_checked_too(tmp_path, monkeypatch) -> None:
    root = make(tmp_path, monkeypatch, "hybrid")
    monkeypatch.delattr(recall_vector, "search_batch")
    _corpus(root, blk(KEPT))
    assert set(shown(HybridBackend(BACKENDS["hybrid"])._vector_search(QUERY, root))) == {KEPT, OTHER}


def test_recall_serves_a_pending_vector_row_only_to_the_call_that_asks(tmp_path, monkeypatch) -> None:
    root = make(tmp_path, monkeypatch, "local")
    _corpus(root, blk(SRC).replace("active", "pending") + blk(KEPT))
    assert set(shown(recall(root, QUERY))) == {KEPT, OTHER}
    assert set(shown(recall(root, QUERY, include_pending=True))) == {SRC, KEPT, OTHER}


def test_the_rows_of_a_database_are_checked_against_the_database(tmp_path, monkeypatch, capsys) -> None:
    """``mind-mem-recall`` with a database store: a file of the same name neither holds a row back nor lends its text."""
    root = make(tmp_path, monkeypatch, "sqlite")
    config = Path(root, "mind-mem.json")
    stored = {**json.loads(config.read_text(encoding="utf-8")), "recall": {}, "block_store": {"backend": "postgres", "dsn": "unused"}}
    config.write_text(json.dumps(stored), encoding="utf-8")
    live = [
        {"_id": SRC, "_source_file": DECISIONS, "Statement": NEW, "Status": "active"},
        {"_id": DER, "_source_file": DECISIONS, "Statement": "GONE", "Status": "tombstoned"},
    ]
    monkeypatch.setattr("mind_mem.storage.iter_blocks", lambda *_a, **_k: iter(live))
    rows = [_row(SRC), _row(DER), _row(KEPT)]
    monkeypatch.setattr(_recall_core.PostgresRecallBackend, "search", lambda *_a, **_k: rows)
    monkeypatch.setattr("sys.argv", ["mind-mem-recall", "--query", QUERY, "--workspace", root, "--json"])
    _recall_core.main()
    assert [(r["_id"], r["excerpt"]) for r in json.loads(capsys.readouterr().out)] == [(SRC, NEW)]


@pytest.mark.parametrize("source", ["?", "", None])
def test_a_database_row_with_no_source_file_is_bound_by_its_id(tmp_path, monkeypatch, source) -> None:
    """The database need not keep a file for a block (a migrated or an applied one): a live one stays, a withheld one goes."""
    root = make(tmp_path, monkeypatch, "sqlite")
    config = Path(root, "mind-mem.json")
    rows = [{**_row(i), "file": source, "status": "active"} for i in (KEPT, SRC, DER, "D-20260101-099")]
    assert search_exits.current_rows(rows, root) == []  # a file corpus: a row that names no file is not shown
    stored = {**json.loads(config.read_text(encoding="utf-8")), "recall": {}, "block_store": {"backend": "postgres", "dsn": "unused"}}
    config.write_text(json.dumps(stored), encoding="utf-8")
    live = [
        {"_id": SRC, "Statement": NEW, "Status": "active"},
        {"_id": DER, "Statement": "GONE", "Status": "tombstoned"},
        {"_id": KEPT, "Statement": "HELD", "Status": "quarantined"},
    ]
    reads: list[int] = []
    monkeypatch.setattr("mind_mem.storage.iter_blocks", lambda *_a, **_k: reads.append(1) or iter(live))
    assert [(r["_id"], r["excerpt"]) for r in search_exits.current_rows(rows, root)] == [(SRC, NEW)]
    assert reads == [1]


def test_the_default_scan_never_calls_the_check(tmp_path, monkeypatch, capsys) -> None:
    root = make(tmp_path, monkeypatch, "sqlite")
    Path(root, sqlite_index.DB_REL_PATH).unlink()
    config = Path(root, "mind-mem.json")
    config.write_text(json.dumps({**json.loads(config.read_text(encoding="utf-8")), "recall": {}}), encoding="utf-8")
    calls: list[int] = []
    monkeypatch.setattr(search_exits, "current_rows", lambda rows, *_a, **_k: calls.append(len(rows)) or rows)
    monkeypatch.setattr("sys.argv", ["mind-mem-recall", "--query", QUERY, "--workspace", root])
    _recall_core.main()
    assert TEXT[SRC] in capsys.readouterr().out
    assert len(recall(root, QUERY)) == 4 and len(HybridBackend({}).search(QUERY, root)) == 4
    assert calls == []

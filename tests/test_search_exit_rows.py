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
from mind_mem.request_context import RequestContext, bind_request_context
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


def test_all_sources_of_a_search_are_read_with_one_call(ws, monkeypatch) -> None:
    real, calls = content_lifecycle.live_content_blocks, []

    def counted(workspace: str, *, blocks: list[dict[str, Any]] | None = None, **kwargs: Any) -> Any:
        calls.append(sorted({b["file"] for b in blocks or []}))
        return real(workspace, blocks=blocks, **kwargs)

    monkeypatch.setattr(content_lifecycle, "live_content_blocks", counted)
    assert [r["_id"] for r in current_rows([_row(), _row(OTHER, "tasks/TASKS.md")], ws)] == [SRC, OTHER]
    assert calls == [[DECISIONS, "tasks/TASKS.md"]]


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


def _database(root: str, monkeypatch: pytest.MonkeyPatch, blocks: list[dict[str, Any]], **recall_config: Any) -> list[bool]:
    """Point *root* at a database store that holds *blocks*; the list gets one entry for each read of it."""
    config = Path(root, "mind-mem.json")
    section = {"recall": recall_config, "block_store": {"backend": "postgres", "dsn": "unused"}}
    config.write_text(json.dumps({**json.loads(config.read_text(encoding="utf-8")), **section}), encoding="utf-8")
    reads: list[bool] = []

    def read(*_a: Any, active_only: bool = True, **_k: Any) -> list[dict[str, Any]]:
        reads.append(active_only)
        return [dict(b) for b in blocks if not active_only or b["Status"] == "active"]

    monkeypatch.setattr("mind_mem.storage.iter_blocks", read)
    return reads


def _shown(rows: list[dict[str, Any]], root: str, **kwargs: Any) -> list[tuple[str, str]]:
    return [(r["_id"], r["excerpt"]) for r in search_exits.current_rows(rows, root, **kwargs)]


@pytest.mark.parametrize("source", ["?", "", None, DECISIONS])
def test_a_database_row_is_bound_by_its_id_whatever_file_it_names(tmp_path, monkeypatch, source) -> None:
    """The database need not keep a file for a block (a migrated or an applied one): a live one stays, a withheld one goes."""
    root = make(tmp_path, monkeypatch, "sqlite")
    rows = [{**_row(i), "file": source, "status": "active"} for i in (KEPT, SRC, DER, "D-20260101-099")]
    if source != DECISIONS:
        assert search_exits.current_rows(rows, root) == []  # a file corpus: a row that names no file is not shown
    held = [(SRC, NEW, "active"), (DER, "GONE", "tombstoned"), (KEPT, "HELD", "quarantined")]
    reads = _database(root, monkeypatch, [{"_id": i, "Statement": t, "Status": s} for i, t, s in held])
    assert _shown(rows, root) == [(SRC, NEW)]
    assert reads == [False]  # one read of the database, with the withheld blocks
    assert _shown(rows, root, allow=frozenset({"quarantined"})) == [(KEPT, "HELD"), (SRC, NEW)]


def test_database_rows_keep_their_order_and_score_with_and_without_a_file(tmp_path, monkeypatch) -> None:
    root = make(tmp_path, monkeypatch, "sqlite")
    _database(root, monkeypatch, [{"_id": i, "Statement": i, "Status": "active"} for i in (SRC, DER, KEPT)])
    rows = [{**_row(DER, "?"), "score": 3.0}, {**_row(SRC), "score": 2.0}, {**_row(KEPT, "?"), "score": 1.0}]
    assert [(r["_id"], r["score"]) for r in search_exits.current_rows(rows, root)] == [(DER, 3.0), (SRC, 2.0), (KEPT, 1.0)]


@pytest.mark.parametrize(("local", "stored", "shown"), [("quarantined", "active", True), ("active", "quarantined", False)])
def test_a_local_file_never_overrides_the_status_of_the_database(tmp_path, monkeypatch, local, stored, shown) -> None:
    root = make(tmp_path, monkeypatch, "sqlite")
    _corpus(root, f"[{SRC}]\nDate: 2026-01-01\nStatus: {local}\nStatement: LOCAL\n")
    _database(root, monkeypatch, [{"_id": SRC, "Statement": NEW, "Status": stored}])
    for source in ("?", DECISIONS):
        assert _shown([{**_row(SRC, source), "status": "active"}], root) == ([(SRC, NEW)] if shown else [])


@pytest.mark.parametrize("decision", ["active", "revoked"])
def test_a_release_is_read_from_the_database_and_not_from_a_local_file(tmp_path, monkeypatch, decision) -> None:
    root = make(tmp_path, monkeypatch, "sqlite")
    local = "revoked" if decision == "active" else "active"
    _corpus(root, f"[{KEPT}]\nDate: 2026-01-01\nStatus: {local}\nStatement: release\nReleases: IMP-20260101-001\n")
    blocks = [
        {"_id": "IMP-20260101-001", "Statement": NEW, "Status": "quarantined"},
        {"_id": KEPT, "Statement": "release", "Status": decision, "Releases": "IMP-20260101-001"},
    ]
    _database(root, monkeypatch, blocks)
    assert _shown([_row("IMP-20260101-001", "?")], root) == ([("IMP-20260101-001", NEW)] if decision == "active" else [])


def test_content_categories_keep_a_database_row_with_no_file(tmp_path, monkeypatch) -> None:
    root = make(tmp_path, monkeypatch, "sqlite")
    gate = {"enabled": True, "content_categories": {"enabled": True, "ttl_days": {"infra": 30, "status": 30}}}
    _database(root, monkeypatch, [{"_id": SRC, "Statement": NEW, "Status": "active"}], validity_gate=gate)
    assert _shown([_row(SRC, "?")], root) == [(SRC, NEW)]


ALICE, BOB = "agents/alice/decisions/DECISIONS.md", "agents/bob/decisions/DECISIONS.md"


@pytest.mark.parametrize(
    ("old", "now", "file"),
    [
        (ALICE, BOB, None),
        (ALICE, "", None),
        ("?", BOB, None),
        (DECISIONS, BOB, None),
        ("../x.md", "../x.md", None),
        (ALICE, "agents/alice/tasks/TASKS.md", "agents/alice/tasks/TASKS.md"),
        ("?", DECISIONS, DECISIONS),
        (DECISIONS, "", DECISIONS),
    ],
)
def test_a_database_row_is_shown_only_in_the_namespace_that_let_it_through(tmp_path, monkeypatch, old, now, file) -> None:
    """The access check read the file in the index. A block that moved to another namespace is not shown under the old one."""
    root = make(tmp_path, monkeypatch, "sqlite")
    _database(root, monkeypatch, [{"_id": SRC, "_source_file": now, "Statement": NEW, "Status": "active"}])
    shown_rows = search_exits.current_rows([_row(SRC, old)], root)
    assert [(r["excerpt"], r["file"]) for r in shown_rows] == ([(NEW, file)] if file else [])


def test_a_revoked_credential_of_the_database_is_dropped(tmp_path, monkeypatch) -> None:
    root = make(tmp_path, monkeypatch, "sqlite")
    gate = {"enabled": True, "content_categories": {"enabled": True, "ttl_days": {"infra": 30, "status": 30}}}
    both = {"_source_file": DECISIONS, "Statement": NEW, "ContentCategory": "credential"}
    _database(root, monkeypatch, [{"_id": SRC, "Status": "revoked", **both}, {"_id": KEPT, "Status": "active", **both}], validity_gate=gate)
    assert _shown([_row(SRC), _row(KEPT)], root, allow=frozenset({"revoked"})) == [(KEPT, NEW)]


def test_the_store_that_the_request_chose_is_asked(tmp_path, monkeypatch) -> None:
    """A request binds its config: the check asks that store and not the one that ``mind-mem.json`` names by now."""
    root = make(tmp_path, monkeypatch, "sqlite")
    config = Path(root, "mind-mem.json")
    disk = config.read_text(encoding="utf-8")
    _database(root, monkeypatch, [])
    bound = json.loads(config.read_text(encoding="utf-8"))
    config.write_text(disk, encoding="utf-8")
    asked: list[Any] = []

    def read(_ws: str, config: Any = None, **_k: Any) -> list[dict[str, Any]]:
        asked.append(config["block_store"]["backend"] if config and "block_store" in config else None)
        return [{"_id": SRC, "Statement": NEW, "Status": "active"}]

    monkeypatch.setattr("mind_mem.storage.iter_blocks", read)
    with bind_request_context(RequestContext(workspace=root, config=bound, config_hash="h", index_anchor="a")):
        assert _shown([_row(SRC, "?")], root) == [(SRC, NEW)]
    assert asked == ["postgres"]


def test_a_database_that_cannot_be_read_shows_nothing(tmp_path, monkeypatch) -> None:
    root = make(tmp_path, monkeypatch, "sqlite")
    _database(root, monkeypatch, [])
    monkeypatch.setattr("mind_mem.storage.iter_blocks", lambda *_a, **_k: 1 / 0)
    assert search_exits.current_rows([_row(SRC, "?"), _row(DER)], root) == []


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

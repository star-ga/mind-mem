# Copyright 2026 STARGA, Inc.
"""A condition of a recall is applied before a leg cuts its candidates, on every leg and every store.

300 blocks hold the words of the query. 295 rank first and fail the condition, 5 rank behind place 200 and
meet it. A leg that cuts its candidates first and applies the condition to the rest loses the 5.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Iterator

import pytest

from mind_mem import sqlite_index
from mind_mem.hybrid_recall import HybridBackend
from mind_mem.init_workspace import init
from mind_mem.mcp.tools import recall as recall_tool
from mind_mem.recall import recall
from mind_mem.recall_vector import VectorBackend

QUERY = "zebra launch"
FIRST = 295
WANTED = {f"T-20260301-{i:03d}" for i in range(5)}
ACL = {"default_policy": "read", "agents": {"reader": {"namespaces": ["tasks"], "write": [], "read": ["tasks"]}}}

#: condition -> (arguments of the recall, fields of the 295 that fail it, fields of the 5 that meet it)
CONDITIONS: dict[str, tuple[dict[str, Any], dict[str, str], dict[str, str]]] = {
    "date": ({"since": "2026-03-01", "until": "2026-03-31"}, {}, {}),
    "date_slashes": ({"since": "2026-03-01", "until": "2026-03-31"}, {}, {"Date": "2026/03/15 (Sun) 02:21"}),
    "lifecycle": ({"lifecycle": "durable"}, {"Lifecycle": "ephemeral"}, {}),
    "event_id": ({"event_id": "ev-7"}, {"EventId": "EV-8"}, {"EventId": "EV-7"}),
    "min_maturity": ({"min_maturity": 0.5}, {"Maturity": "0.1"}, {}),
    "access": ({"agent_id": "reader"}, {}, {}),
    "active_only": ({"active_only": True}, {"Status": "draft"}, {}),
}
_VECTOR = {"index_path": ".mind-mem-vectors", "model": "stub", "dimension": 4, "vector_enabled": True, "dedup": {"enabled": False}}
LEGS: dict[str, dict[str, Any]] = {
    "scan": {"backend": "scan"},
    "sqlite": {"backend": "sqlite"},
    "local": {**_VECTOR, "backend": "vector", "provider": "local"},
    "sqlite_vec": {**_VECTOR, "backend": "vector", "provider": "sqlite_vec"},
}


def _embed(_self: Any, texts: list[str]) -> list[list[float]]:
    """The 5 lie farther from the query than each of the 295, which differ enough for a search to use them."""
    numbers = [int(found[1]) if (found := re.search(r"number (\d+)", t)) else 0 for t in texts]
    return [[0.5, 1.0, 0.0, 0.0] if "farword" in t else [1.0, 0.0, n % 10 / 12, 0.0] for t, n in zip(texts, numbers)]


def _blocks(condition: str, *, words: bool = True, repeat: int = 1) -> list[dict[str, Any]]:
    _, failing, meeting = CONDITIONS[condition]
    first = [
        {
            "_id": f"D-20260514-{i:05d}",
            "_source_file": "decisions/DECISIONS.md",
            "Date": "2026-05-14",
            "Status": "active",
            "Statement": f"{QUERY} {QUERY} {QUERY} number {i}",
            **failing,
        }
        for i in range(FIRST * repeat)
    ]
    text = f"a longer farword note that names the {QUERY if words else 'thing'} once among many other plain words"
    last = [
        {"_id": i, "_source_file": "tasks/TASKS.md", "Date": "2026-03-15", "Status": "active", "Statement": text, **meeting}
        for i in sorted(WANTED)
    ]
    return first + last


def _write(root: str, blocks: list[dict[str, Any]]) -> None:
    for name in ("decisions/DECISIONS.md", "tasks/TASKS.md"):
        rows = [b for b in blocks if b["_source_file"] == name]
        text = "".join(f"[{b['_id']}]\n" + "".join(f"{k}: {v}\n" for k, v in b.items() if k[0] != "_") + "\n" for b in rows)
        Path(root, name).write_text(text, encoding="utf-8")


def _files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recall_config: dict[str, Any], blocks: list[dict[str, Any]]) -> str:
    if recall_config.get("provider") == "sqlite_vec":
        pytest.importorskip("sqlite_vec")
    root = str(tmp_path / "ws")
    init(root)
    _write(root, blocks)
    monkeypatch.setattr(VectorBackend, "embed", _embed)
    monkeypatch.setattr(VectorBackend, "_embed_for_provider", _embed)
    path = Path(root, "mind-mem.json")
    config = {**json.loads(path.read_text(encoding="utf-8")), "recall": {**recall_config, "knee_cutoff": False}}
    path.write_text(json.dumps(config), encoding="utf-8")
    Path(root, "mind-mem-acl.json").write_text(json.dumps(ACL), encoding="utf-8")
    if recall_config["backend"] != "scan":
        sqlite_index.build_index(root)
    if "provider" in recall_config:
        VectorBackend(recall_config).index(root)
    monkeypatch.setattr(recall_tool, "_workspace", lambda: root)
    return root


@pytest.fixture
def database(tmp_path: Path) -> Iterator[tuple[str, Any]]:
    """A workspace on a scratch schema of a live Postgres."""
    psycopg = pytest.importorskip("psycopg")
    dsn = os.environ.get("MIND_MEM_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set: no live Postgres available")
    from mind_mem.block_store_postgres import PostgresBlockStore

    schema = f"mm_cond_{uuid.uuid4().hex[:12]}"
    root = tmp_path / "pgws"
    root.mkdir()
    config = {"block_store": {"backend": "postgres", "dsn": dsn, "schema": schema}}
    (root / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "mind-mem-acl.json").write_text(json.dumps(ACL), encoding="utf-8")
    store = PostgresBlockStore(dsn=dsn, schema=schema, workspace=str(root))
    store._ensure_schema()
    try:
        yield str(root), store
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        store.close()


def _fill(store: Any, blocks: list[dict[str, Any]]) -> None:
    """The rows as ``write_block`` stores them, in one statement."""
    from mind_mem.block_store_postgres import _active_from_status_sql, _block_to_row, _embedding_to_pg, _sql

    dim = store._embedding_dim
    with store._get_pool().connection() as conn, conn.cursor() as cur:
        cur.executemany(
            _sql(store._schema, "INSERT INTO {s}.blocks (id, file_path, content, metadata) VALUES (%s, %s, %s, %s::jsonb)"),
            [_block_to_row(b) for b in blocks],
        )
        cur.execute(_sql(store._schema, "UPDATE {s}.blocks SET active = {a}", a=_active_from_status_sql()))
        if store._has_vector:
            for block in blocks:
                vector = _embed(None, [block["Statement"]])[0] + [0.0] * (dim - 4)
                cur.execute(
                    _sql(store._schema, "UPDATE {s}.blocks SET embedding = %s::vector WHERE id = %s"),
                    (_embedding_to_pg(vector), block["_id"]),
                )


def _ids(hits: list[dict[str, Any]]) -> set[str]:
    return {h["_id"] for h in hits}


def _tool_ids(limit: int = 10, **arguments: Any) -> set[str]:
    reply = json.loads(recall_tool._recall_impl(QUERY, limit=limit, **arguments))
    return _ids(reply["results"])


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("leg", LEGS)
def test_the_engine_finds_each_block_that_meets_the_condition(tmp_path, monkeypatch, leg, condition) -> None:
    # 1180 rows fail first: the text index read 1000 rows before it looked at the condition.
    root = _files(tmp_path, monkeypatch, LEGS[leg], _blocks(condition, repeat=4 if leg == "sqlite" else 1))
    assert _ids(recall(root, QUERY, limit=10, **CONDITIONS[condition][0])) == WANTED


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("leg", ("sqlite", "local", "sqlite_vec"))
def test_the_tool_finds_each_block_that_meets_the_condition(tmp_path, monkeypatch, leg, condition) -> None:
    _files(tmp_path, monkeypatch, LEGS[leg], _blocks(condition))
    assert _tool_ids(**CONDITIONS[condition][0]) == WANTED


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("leg", ("local", "sqlite_vec"))
def test_the_fusion_finds_a_block_that_only_the_vector_leg_knows(tmp_path, monkeypatch, leg, condition) -> None:
    root = _files(tmp_path, monkeypatch, LEGS[leg], _blocks(condition, words=False))
    hits = HybridBackend(LEGS[leg]).search(QUERY, root, limit=10, **CONDITIONS[condition][0])
    assert _ids(hits) == WANTED


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("words", (True, False), ids=("text", "vector"))
def test_the_database_finds_each_block_that_meets_the_condition(database, monkeypatch, words, condition) -> None:
    root, store = database
    _fill(store, _blocks(condition, words=words))
    if not words:
        if not store._has_vector:
            pytest.skip("no vector extension on this server")
        config = json.loads(Path(root, "mind-mem.json").read_text(encoding="utf-8"))
        Path(root, "mind-mem.json").write_text(
            json.dumps({**config, "recall": {"vector_enabled": True, "provider": "postgres"}}), encoding="utf-8"
        )
        vector = [1.0] + [0.0] * (store._embedding_dim - 1)
        monkeypatch.setattr(VectorBackend, "_embed_for_provider", lambda _self, texts: [vector for _ in texts])
    monkeypatch.setattr(recall_tool, "_workspace", lambda: root)
    arguments = CONDITIONS[condition][0]
    assert _ids(recall(root, QUERY, limit=10, **arguments)) == WANTED
    assert _tool_ids(**arguments) == WANTED


def test_the_database_reads_past_a_namespace_that_no_search_may_enter(database) -> None:
    root, store = database
    blocks = _blocks("access")
    _fill(store, [{**b, "_source_file": "archive/decisions/DECISIONS.md"} if b["_id"] not in WANTED else b for b in blocks])
    config = json.loads(Path(root, "mind-mem.json").read_text(encoding="utf-8"))
    config["recall"] = {"namespace_properties": {"archive": {"reachability": "direct-only"}}}
    Path(root, "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    assert _ids(recall(root, QUERY, limit=10)) == WANTED


@pytest.mark.parametrize("leg", ("sqlite", "local", "sqlite_vec"))
@pytest.mark.parametrize("arguments", ({}, CONDITIONS["date"][0]), ids=("no_filter", "date"))
def test_rows_withheld_since_the_index_take_no_place(tmp_path, monkeypatch, leg, arguments) -> None:
    """The index says ``active``; the files say quarantined. The rows stay hidden and the 5 behind them come."""
    blocks = _blocks("date")
    root = _files(tmp_path, monkeypatch, LEGS[leg], blocks)
    late = [b if b["_id"] in WANTED else {**b, "Status": "quarantined", "Date": "2026-03-20"} for b in blocks]
    _write(root, late)
    assert _ids(recall(root, QUERY, limit=10, **arguments)) == WANTED
    assert _ids(HybridBackend(LEGS[leg]).search(QUERY, root, limit=10, **arguments)) == WANTED


def test_a_quarantined_block_that_meets_the_condition_stays_hidden(database, tmp_path, monkeypatch) -> None:
    hidden = {"_id": "T-20260301-900", "_source_file": "tasks/TASKS.md", "Date": "2026-03-16", "Status": "quarantined", "Statement": QUERY}
    blocks = [*_blocks("date"), hidden]
    root, store = database
    _fill(store, blocks)
    arguments = CONDITIONS["date"][0]
    assert _ids(recall(root, QUERY, limit=50, **arguments)) == WANTED
    for leg in LEGS:
        (tmp_path / leg).mkdir()
        assert _ids(recall(_files(tmp_path / leg, monkeypatch, LEGS[leg], blocks), QUERY, limit=50, **arguments)) == WANTED


@pytest.mark.parametrize("leg", ("sqlite", "hybrid"))
def test_the_graph_leg_spends_its_places_on_blocks_that_meet_the_condition(tmp_path, monkeypatch, leg) -> None:
    """One hit in March names 60 later blocks and one other block of March: that one takes a place."""
    later = [f"D-20260514-{i:03d}" for i in range(60)]
    seed = {"_id": "T-20260301-000", "_source_file": "tasks/TASKS.md", "Date": "2026-03-15", "Status": "active", "Statement": QUERY}
    seed["Context"] = ", ".join([*later, "T-20260301-001"])
    near = {"_id": "T-20260301-001", "_source_file": "tasks/TASKS.md", "Date": "2026-03-16", "Status": "active", "Statement": "other text"}
    rest = [
        {"_id": i, "_source_file": "decisions/DECISIONS.md", "Date": "2026-05-14", "Status": "active", "Statement": "other text"}
        for i in later
    ]
    arguments = CONDITIONS["date"][0]
    if leg == "sqlite":
        root = _files(tmp_path, monkeypatch, LEGS["sqlite"], [seed, near, *rest])
        hits = recall(root, QUERY, limit=10, graph_boost=True, **arguments)
    else:
        config = {**LEGS["local"], "retrieval": {"multi_hop": {"enabled": True, "max_hops": 1}}, "vector_weight": 0.0}
        root = _files(tmp_path, monkeypatch, config, [seed, near, *rest])
        hits = HybridBackend(config).search(QUERY, root, limit=10, **arguments)
    assert _ids(hits) == {"T-20260301-000", "T-20260301-001"}


def test_a_text_leg_that_met_its_bound_says_so(tmp_path, monkeypatch) -> None:
    from mind_mem import recall_conditions

    blocks = _blocks("date")
    root = _files(tmp_path, monkeypatch, LEGS["sqlite"], blocks)
    _write(root, [b if b["_id"] in WANTED else {**b, "Status": "quarantined"} for b in blocks])
    monkeypatch.setattr(recall_conditions, "READ_ON_CAP", 200)
    monkeypatch.setattr(sqlite_index, "_FILTERED_FETCH_CAP", 200)
    answer = recall(root, QUERY, limit=10)
    assert answer == []
    assert answer.degraded["reason"] == "read_bound"
    assert answer.degraded["rows_read"] == "200"


@pytest.mark.parametrize("cap", (10_000, 250))
def test_a_remote_vector_index_is_read_in_steps_up_to_the_bound(tmp_path, monkeypatch, cap) -> None:
    from mind_mem import recall_conditions, recall_vector

    root = _files(tmp_path, monkeypatch, LEGS["local"], _blocks("date"))
    ranking = VectorBackend(LEGS["local"]).search(root, QUERY, limit=1000)
    asked: list[int] = []

    def remote(_self: Any, _workspace: str, _query: str, limit: int, _active_only: bool) -> list[dict[str, Any]]:
        asked.append(limit)
        return [dict(row) for row in ranking[:limit]]

    monkeypatch.setattr(VectorBackend, "_search_qdrant", remote)
    monkeypatch.setattr(recall_conditions, "READ_ON_CAP", cap)
    monkeypatch.setattr(recall_vector, "READ_ON_CAP", cap)
    conditions = recall_conditions.RecallConditions(**CONDITIONS["date"][0])
    answer = VectorBackend({**LEGS["local"], "provider": "qdrant"}).search(root, QUERY, limit=10, conditions=conditions)
    if cap == 250:
        assert (asked, answer, answer.degraded["reason"]) == ([200, 250], [], "read_bound")
    else:
        assert (asked, _ids(answer), answer.degraded) == ([200, 800], WANTED, None)


ODD_FIELDS: tuple[dict[str, Any], ...] = (
    {},
    {"Date": ""},
    {"Date": "2026-03-15 10:00"},
    {"Date": "2026-03-15T10:00:00Z"},
    {"Date": "on 2026/03/31, late"},
    {"Date": "2026-04-01"},
    {"Date": "March 2026"},
    {"Date": ["2026-03-15"]},
    {"Date": "2026-03-01", "Lifecycle": " Durable "},
    {"Date": "2026-03-01", "Lifecycle": "ephemeral", "EventId": " ev-7"},
    {"Date": "2026-03-01", "Lifecycle": [], "EventId": "EV-70"},
    {"Date": "2026-03-01", "Status": "draft", "Maturity": "0.9"},
    {"Date": "2026-03-01", "Status": "draft", "Maturity": "much"},
)


@pytest.mark.parametrize("condition", [c for c in CONDITIONS if c not in ("access", "active_only")])
def test_the_query_of_the_database_decides_as_the_filters_do(database, condition) -> None:
    from mind_mem._recall_core import _pg_block_to_hit
    from mind_mem.recall_conditions import RecallConditions

    _, store = database
    base = {"_source_file": "decisions/DECISIONS.md", "Status": "active", "Statement": QUERY}
    _fill(store, [{**base, "_id": f"D-20260301-{i:03d}", **fields} for i, fields in enumerate(ODD_FIELDS)])
    conditions = RecallConditions(**CONDITIONS[condition][0])
    everything = [_pg_block_to_hit(block, 1.0) for block in store.hybrid_search(QUERY, limit=100)]
    assert len(everything) == len(ODD_FIELDS)
    expected = _ids(conditions.keep_hits(everything))
    assert 0 < len(expected) < len(ODD_FIELDS)
    assert _ids(store.hybrid_search(QUERY, limit=100, conditions=conditions)) == expected

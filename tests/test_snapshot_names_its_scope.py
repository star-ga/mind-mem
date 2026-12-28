# Copyright 2026 STARGA, Inc.
"""A Postgres snapshot says what it covers, and a rewind clears no row that the snapshot does not name.

The rewind reads the scope from the stored manifest. A manifest with no scope
(a claimed id whose process ended before the snapshot, or a snapshot of a few
files from an older release) says nothing about the rest of the store, so the
rewind is refused and every row stays. The Postgres legs read
``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import pytest
from _restore_scope import restoring

from mind_mem.block_store import BlockStoreError
from mind_mem.rollback_rows import _database_apply_lock
from mind_mem.snapshot_rewind import _proven_scope, snapshot_manifest

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
_FILE = "decisions/DECISIONS.md"
_LIVE = {"D-1": _FILE, "D-2": "tasks/TASKS.md"}
_V2: dict[str, Any] = {"files": [_FILE], "version": 2}
_NOT_PROVEN: list[tuple[Any, str]] = [
    ({}, "never finished"),
    (None, "never finished"),
    ([], "never finished"),
    ("*", "never finished"),
    (_V2, "does not say what it covers"),
    ({**_V2, "scope": [], "rows": 1}, "does not say what it covers"),
    ({**_V2, "scope": "", "rows": 1}, "does not say what it covers"),
    ({**_V2, "scope": [""], "rows": 1}, "does not say what it covers"),
    ({**_V2, "scope": _FILE, "rows": 1}, "does not say what it covers"),
    ({**_V2, "scope": [_FILE, 7], "rows": 1}, "does not say what it covers"),
    ({**_V2, "scope": True, "rows": 1}, "does not say what it covers"),
    ({**_V2, "scope": "*"}, "does not say what it covers"),
    ({**_V2, "scope": [_FILE]}, "does not say how many rows"),
    ({**_V2, "scope": "*", "rows": True}, "does not say what it covers"),
    ({**_V2, "scope": "*", "rows": 4}, "taken with 4 rows and holds 1"),
    ({**_V2, "scope": "*", "rows": 1, "version": 99}, "unknown version 99"),
]


@pytest.mark.parametrize(("manifest", "why"), _NOT_PROVEN, ids=lambda v: json.dumps(v)[:60])
def test_a_manifest_that_proves_no_scope_is_refused(manifest: Any, why: str) -> None:
    with pytest.raises(BlockStoreError, match=why) as refused:
        _proven_scope(manifest, "mm", "20261226-010101", ["D-1"], _LIVE)
    assert "nothing was changed" in str(refused.value)


def test_both_named_scopes_are_proven() -> None:
    assert _proven_scope(snapshot_manifest([_FILE], "s", [_FILE], 1), "mm", "s", ["D-1"], _LIVE) == (_FILE,)
    assert _proven_scope(snapshot_manifest([_FILE], "s", None, 1), "mm", "s", ["D-1"], _LIVE) is None
    assert _proven_scope(snapshot_manifest([], "s", None, 0), "mm", "s", [], _LIVE) is None  # it proves an empty store


def test_a_statement_is_offered_only_with_what_it_would_remove() -> None:
    def said(manifest: Any, saved: list[str]) -> str:
        with pytest.raises(BlockStoreError) as refused:
            _proven_scope(manifest, "mm", "s", saved, _LIVE)
        return str(refused.value)

    assert "UPDATE" not in said({}, []) and "UPDATE" not in said(_V2, [])
    text = said(_V2, ["D-1"])
    assert "UPDATE" in text and "would REMOVE 1 of them that it does not hold: D-2" in text
    text = said({**_V2, "scope": [_FILE]}, ["D-1"])  # the form of 5.0.4 to 5.0.6 for a few files
    assert '{"rows":1}' in text and '"scope"' not in text and "would remove no row" in text


@pytest.fixture
def store() -> Any:
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    psycopg = pytest.importorskip("psycopg")
    from mind_mem.block_store_postgres import PostgresBlockStore

    schema = f"scope_{uuid.uuid4().hex[:10]}"
    pg = PostgresBlockStore(_DSN, schema=schema)
    pg._ensure_schema()
    with psycopg.connect(_DSN, autocommit=True) as conn:
        for n, path in enumerate([_FILE, _FILE, "tasks/TASKS.md", "entities/people.md"], 1):
            conn.execute(
                f"INSERT INTO {schema}.blocks (id, file_path, content, metadata, active) VALUES (%s, %s, %s, %s::jsonb, TRUE)",
                (f"D-20261226-{n:03d}", path, f"row {n}", json.dumps({"Statement": f"row {n}", "Status": "active"})),
            )
        yield pg
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
    pg.close()


def _ids(store: Any) -> list[str]:
    return sorted(str(b["_id"]) for b in store.get_all(active_only=False))


def _set_manifest(store: Any, snap_id: str, manifest: Any) -> None:
    import psycopg

    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(
            f"INSERT INTO {store._schema}.snapshots (snap_id, manifest) VALUES (%s, %s::jsonb)"
            " ON CONFLICT (snap_id) DO UPDATE SET manifest = EXCLUDED.manifest",
            (snap_id, json.dumps(manifest)),
        )


def _rewind(store: Any, workspace: Any, snap_id: str) -> str:
    """The refusal of a rewind, or an empty text when it ran."""
    with restoring(str(workspace)):
        try:
            store.restore(snap_id=snap_id)
        except BlockStoreError as refused:
            return str(refused)
    return ""


def _sql(store: Any, sql: str, params: Any = ()) -> list[Any]:
    import psycopg

    with psycopg.connect(_DSN, autocommit=True) as conn:
        done = conn.execute(sql.replace("{s}", store._schema), params)
        return done.fetchall() if done.description else []


def _older(store: Any, snap_id: str, manifest: dict[str, Any]) -> None:
    """Make *snap_id* look as 5.0.6 left it."""
    _set_manifest(store, snap_id, {k: v for k, v in manifest.items() if k not in ("scope", "rows")})


def test_a_rewind_of_a_claimed_id_with_no_snapshot_keeps_every_row(store: Any, tmp_path: Any) -> None:
    before = _ids(store)
    _set_manifest(store, "20261226-010101", {})
    refusal = _rewind(store, tmp_path, "20261226-010101")
    assert _ids(store) == before and len(before) == 4
    assert "never finished" in refusal and "UPDATE" not in refusal


def test_a_whole_store_snapshot_that_lost_its_rows_keeps_every_row(store: Any, tmp_path: Any) -> None:
    before = _ids(store)
    store.snapshot(snap_id="whole")
    _sql(store, "DELETE FROM {s}.snapshot_blocks WHERE snap_id = 'whole'")
    assert "taken with 4 rows and holds 0" in _rewind(store, tmp_path, "whole") and _ids(store) == before


def test_a_record_that_moved_out_of_the_scope_is_not_replaced(store: Any, tmp_path: Any) -> None:
    store.snapshot(snap_id="one", files_touched=[_FILE])
    _sql(store, "UPDATE {s}.blocks SET file_path = 'tasks/TASKS.md', content = 'later' WHERE id = 'D-20261226-001'")
    refusal = _rewind(store, tmp_path, "one")
    assert "D-20261226-001" in refusal and _sql(store, "SELECT content FROM {s}.blocks WHERE id = 'D-20261226-001'") == [("later",)]


def test_a_snapshot_of_files_that_holds_no_row_says_so(store: Any, tmp_path: Any) -> None:
    _sql(store, "UPDATE {s}.blocks SET file_path = ''")
    store.snapshot(snap_id="empty", files_touched=[_FILE])
    assert "holds no row" in _rewind(store, tmp_path, "empty")


def test_the_file_column_decides_what_a_snapshot_holds(store: Any, tmp_path: Any) -> None:
    before = _ids(store)
    _sql(store, "UPDATE {s}.blocks SET metadata = metadata || '{\"_source_file\": \"other.md\"}' WHERE id = 'D-20261226-001'")
    assert store.snapshot(snap_id="one", files_touched=[_FILE])["rows"] == 2
    assert _rewind(store, tmp_path, "one") == "" and _ids(store) == before


def test_a_rewind_touches_only_the_rows_that_changed(store: Any, tmp_path: Any) -> None:
    store.snapshot(snap_id="whole")
    _sql(store, "UPDATE {s}.blocks SET created_at = '2020-01-01', updated_at = '2020-01-01'")
    _sql(store, "UPDATE {s}.blocks SET content = 'later' WHERE id = 'D-20261226-002'")
    assert _rewind(store, tmp_path, "whole") == ""
    rows = _sql(store, "SELECT content, created_at::date::text, updated_at::date::text = '2020-01-01' FROM {s}.blocks ORDER BY id")
    assert rows == [(f"row {n}", "2020-01-01", n != 2) for n in range(1, 5)]


def test_a_rewind_waits_for_the_write_gate(store: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import psycopg

    from mind_mem import rollback_rows

    monkeypatch.setattr(rollback_rows, "WRITE_GATE_WAIT", 0.3)
    store.snapshot(snap_id="whole")
    with psycopg.connect(_DSN, autocommit=True) as other:
        other.execute("SELECT pg_advisory_lock_shared(hashtextextended(%s, 0))", (rollback_rows.write_gate_key(store._schema),))
        assert "write gate" in _rewind(store, tmp_path, "whole")
    assert _rewind(store, tmp_path, "whole") == ""


def test_the_recorded_rewind_names_the_rows_and_waits_for_an_apply(store: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import apply_engine, governance_gate, rollback_rows, storage
    from mind_mem.mind_filelock import LockTimeout

    monkeypatch.setattr(apply_engine, "_store_for", lambda _ws: store)
    monkeypatch.setattr(storage, "_backend_name", lambda _ws: "postgres")
    monkeypatch.setattr(rollback_rows, "APPLY_LOCK_WAIT", 0.3)
    seen: list[dict[str, Any]] = []
    gate = governance_gate.get_gate(str(tmp_path))
    real = gate.admit_batch
    monkeypatch.setattr(gate, "admit_batch", lambda **given: seen.append(given) or real(**given))
    snap_dir = tmp_path / "intelligence" / "applied" / "20261226-020202"
    store.snapshot(str(snap_dir))
    _sql(store, "DELETE FROM {s}.blocks WHERE id = 'D-20261226-003'")
    _sql(store, "INSERT INTO {s}.blocks (id, file_path, content) VALUES ('D-20261226-009', '', 'later')")
    with _database_apply_lock(store, 1.0), pytest.raises(LockTimeout):
        apply_engine.rewind_snapshot(str(tmp_path), str(snap_dir))
    assert "D-20261226-009" in _ids(store) and seen == []
    apply_engine.rewind_snapshot(str(tmp_path), str(snap_dir))
    said = seen[0]["metadata"]
    assert (said["reinstated_count"], said["withdrawn_block_ids"]) == (4, ["D-20261226-009"])
    assert _ids(store) == [f"D-20261226-{n:03d}" for n in range(1, 5)]


def test_a_rewind_of_an_older_snapshot_of_one_file_keeps_the_rows_of_the_other_files(store: Any, tmp_path: Any) -> None:
    before = _ids(store)
    manifest = store.snapshot(snap_id="20261201-010101", files_touched=[_FILE])
    _older(store, "20261201-010101", manifest)
    refusal = _rewind(store, tmp_path, "20261201-010101")
    assert _ids(store) == before
    assert "would REMOVE 2 of them that it does not hold: D-20261226-003, D-20261226-004" in refusal


def test_the_step_that_the_refusal_names_makes_an_older_whole_store_snapshot_usable(store: Any, tmp_path: Any) -> None:
    import psycopg

    before = _ids(store)
    manifest = store.snapshot(snap_id="nightly")
    _older(store, "nightly", manifest)
    step = _rewind(store, tmp_path, "nightly").split("`")[1]
    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(step)
        conn.execute(f"DELETE FROM {store._schema}.blocks WHERE id = 'D-20261226-003'")
    with restoring(str(tmp_path)):
        store.restore(snap_id="nightly")
    assert _ids(store) == before


def test_the_step_for_an_older_snapshot_of_one_file_keeps_the_rows_of_the_other_files(store: Any, tmp_path: Any) -> None:
    before = _ids(store)
    manifest = store.snapshot(snap_id="one", files_touched=[_FILE])
    _set_manifest(store, "one", {k: v for k, v in manifest.items() if k != "rows"})
    _sql(store, "INSERT INTO {s}.blocks (id, file_path, content) VALUES ('D-20261226-008', %s, 'later')", (_FILE,))
    refusal = _rewind(store, tmp_path, "one")
    assert "would REMOVE 1 later rows of these files: D-20261226-008" in refusal
    _sql(store, refusal.split("`")[1])
    assert _rewind(store, tmp_path, "one") == "" and _ids(store) == before


def test_a_later_record_with_no_file_refuses_a_rewind_of_some_files(store: Any, tmp_path: Any) -> None:
    """The successor of a supersede names no file: put back beside it, the old decision would be active too."""
    store.snapshot(snap_id="one", files_touched=[_FILE])
    _sql(store, "INSERT INTO {s}.blocks (id, file_path, content) VALUES ('D-20261226-009', '', 'the successor')")
    before = _ids(store)
    refusal = _rewind(store, tmp_path, "one")
    assert "D-20261226-009" in refusal and "rollback_proposal" in refusal and _ids(store) == before


def test_a_row_with_another_text_loses_the_embedding_of_that_text(store: Any, tmp_path: Any) -> None:
    if not _sql(store, "SELECT 1 FROM information_schema.columns WHERE table_schema = '{s}' AND column_name = 'embedding'"):
        pytest.skip("this server has no vector type")
    store.snapshot(snap_id="whole")
    vector = "[" + ",".join(["0.5"] * store._embedding_dim) + "]"
    _sql(store, "UPDATE {s}.blocks SET embedding = %s", (vector,))
    _sql(store, "UPDATE {s}.blocks SET content = 'later' WHERE id = 'D-20261226-002'")
    assert _rewind(store, tmp_path, "whole") == ""
    empty = _sql(store, "SELECT id FROM {s}.blocks WHERE embedding IS NULL")
    assert empty == [("D-20261226-002",)]


def test_the_retry_of_an_undo_does_not_name_the_rewind_on_postgres(store: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import apply_restore

    snap_dir = tmp_path / "intelligence" / "applied" / "20261226-030303"
    snap_dir.mkdir(parents=True)
    said = {}
    for name, target in (("postgres", store), ("files", None)):
        monkeypatch.setattr(apply_restore, "_target", lambda _ws, target=target: target)
        with pytest.raises(apply_restore.RestoreRefused) as refused:
            apply_restore._restore_snapshot_locked(str(tmp_path), str(snap_dir))
        said[name] = str(refused.value)
    assert "rewind" not in said["postgres"] and "new proposal" in said["postgres"] and "rewind_snapshot" in said["files"]


def test_a_new_whole_store_snapshot_is_marked_and_restores(store: Any, tmp_path: Any) -> None:
    import psycopg

    before = _ids(store)
    assert store.snapshot(snap_id="whole")["scope"] == "*"
    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(f"DELETE FROM {store._schema}.blocks")
    with restoring(str(tmp_path)):
        store.restore(snap_id="whole")
    assert _ids(store) == before


def test_the_reply_of_a_rollback_with_no_journal_does_not_send_the_operator_to_the_rewind(tmp_path: Any) -> None:
    from mind_mem.apply_rollback import rollback_applied

    snap_dir = tmp_path / "intelligence" / "applied" / "20261201-010101"
    snap_dir.mkdir(parents=True)
    reply = str(rollback_applied(str(tmp_path), str(snap_dir), {}))
    assert "store.restore" not in reply and "20261201-010101" in reply and "later" in reply


# --------------------------------------------------------------------------- The Markdown store


@pytest.fixture
def folder(tmp_path: Any) -> Any:
    from mind_mem.block_store import MarkdownBlockStore

    (tmp_path / "decisions").mkdir()
    for name in ("DECISIONS", "OTHER"):
        (tmp_path / "decisions" / f"{name}.md").write_text(f"[D-{name}]\nStatement: {name}\nStatus: active\n", encoding="utf-8")
    snap_dir = tmp_path / "intelligence" / "applied" / "20261226-010101"
    store = MarkdownBlockStore(str(tmp_path))
    store.snapshot(str(snap_dir), files_touched=[_FILE])
    (tmp_path / "decisions" / "DECISIONS.md").write_text("later", encoding="utf-8")
    return tmp_path, snap_dir, store


def _put_back(folder: Any) -> tuple[str, str, bool]:
    """``(refusal, the text of the touched file, whether the other file is still there)`` after a rewind."""
    from mind_mem.snapshot_rewind import SnapshotUnproven

    ws, snap_dir, store = folder
    refusal = ""
    with restoring(str(ws)):
        try:
            store.restore(str(snap_dir))
        except SnapshotUnproven as refused:
            refusal = str(refused)
    return refusal, (ws / "decisions" / "DECISIONS.md").read_text(encoding="utf-8"), (ws / "decisions" / "OTHER.md").exists()


def test_a_finished_file_snapshot_has_no_marker_and_is_put_back(folder: Any) -> None:
    assert not (folder[1] / "SNAPSHOT_STARTED").exists()
    refusal, text, other = _put_back(folder)
    assert refusal == "" and "Statement: DECISIONS" in text and other


def test_a_file_snapshot_that_never_finished_is_refused(folder: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import block_store

    def killed(*_args: Any, **_kwargs: Any) -> None:
        raise KeyboardInterrupt

    (folder[1] / "MANIFEST.json").unlink()
    monkeypatch.setattr(block_store, "_build_manifest", killed)
    with pytest.raises(KeyboardInterrupt):
        folder[2].snapshot(str(folder[1]), files_touched=[_FILE])
    refusal, text, other = _put_back(folder)
    assert "never finished" in refusal and text == "later" and other


def test_a_snapshot_with_no_manifest_removes_no_other_file(folder: Any) -> None:
    """What a killed snapshot of 5.0.6 left has no marker."""
    (folder[1] / "MANIFEST.json").unlink()
    refusal, text, other = _put_back(folder)
    assert refusal == "" and "Statement: DECISIONS" in text and other


@pytest.mark.parametrize("scope", [None, [_FILE]], ids=["whole store", "one file"])
def test_a_manifest_that_postgres_exported_is_refused(folder: Any, scope: Any) -> None:
    (folder[1] / "MANIFEST.json").write_text(json.dumps(snapshot_manifest([_FILE], "s", scope, 1)), encoding="utf-8")
    refusal, text, other = _put_back(folder)
    assert "Postgres" in refusal and text == "later" and other


def test_a_file_list_of_an_old_release_removes_no_other_file(folder: Any) -> None:
    (folder[1] / "MANIFEST.json").write_text(json.dumps([_FILE]), encoding="utf-8")
    refusal, text, other = _put_back(folder)
    assert refusal == "" and "Statement: DECISIONS" in text and other


def test_no_shard_is_rewound_when_one_would_refuse(tmp_path: Any) -> None:
    from mind_mem.storage.sharded_pg import ShardedPostgresBlockStore

    class Shard:
        def __init__(self, refusal: str) -> None:
            self.refusal, self.restored = refusal, False

        def rewind_plan(self, **_target: str) -> None:
            if self.refusal:
                raise BlockStoreError(self.refusal)

        def restore(self, *_args: Any, **_kwargs: Any) -> None:
            self.restored = True

    cluster = ShardedPostgresBlockStore.__new__(ShardedPostgresBlockStore)
    shards = {0: Shard(""), 1: Shard("no scope"), 2: Shard("no rows")}
    cluster._stores = shards  # type: ignore[assignment]
    with restoring(str(tmp_path)), pytest.raises(BlockStoreError, match="shard 1: no scope; shard 2: no rows"):
        cluster.restore(snap_id="s")
    assert not any(shard.restored for shard in shards.values())
    shards[1].refusal = shards[2].refusal = ""
    with restoring(str(tmp_path)):
        cluster.restore(snap_id="s")
    assert all(shard.restored for shard in shards.values())

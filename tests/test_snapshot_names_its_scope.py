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
from mind_mem.rollback_rows import restore_rows_in_tx, snapshot_manifest

_DSN = os.environ.get("MIND_MEM_TEST_PG_DSN", "")
_FILE = "decisions/DECISIONS.md"
_UNSCOPED: list[Any] = [
    {},
    None,
    [],
    {"files": [_FILE], "version": 2},
    {"files": [_FILE], "version": 2, "scope": []},
    {"files": [_FILE], "version": 2, "scope": ""},
    {"files": [_FILE], "version": 2, "scope": [""]},
    {"files": [_FILE], "version": 2, "scope": "decisions/DECISIONS.md"},
    {"files": [_FILE], "version": 2, "scope": [_FILE, 7]},
]


class _Row:
    def __init__(self, manifest: Any) -> None:
        self._row = (manifest,)

    def fetchone(self) -> tuple[Any]:
        return self._row


class _Recorder:
    """A connection that hands back one manifest and records each statement."""

    def __init__(self, manifest: Any) -> None:
        self.manifest, self.sent = manifest, []

    def execute(self, query: Any, params: Any = ()) -> _Row:
        self.sent.append((" ".join(query.as_string(None).split()), params))
        return _Row(self.manifest)


@pytest.mark.parametrize("manifest", _UNSCOPED, ids=lambda m: json.dumps(m)[:60])
def test_a_manifest_with_no_scope_is_refused_and_no_statement_changes_a_row(manifest: Any) -> None:
    pytest.importorskip("psycopg")
    conn = _Recorder(manifest)
    with pytest.raises(BlockStoreError, match="does not say what it covers"):
        restore_rows_in_tx(conn, "mm", "20261226-010101")
    assert [q for q, _ in conn.sent if not q.startswith("SELECT")] == []


def test_both_named_scopes_still_restore() -> None:
    """The control of the refusal: a file scope clears its files, a whole-store snapshot clears the store."""
    pytest.importorskip("psycopg")
    files = _Recorder(snapshot_manifest([_FILE], "s1", [_FILE]))
    restore_rows_in_tx(files, "mm", "s1")
    assert [(q, p) for q, p in files.sent if q.startswith("DELETE")] == [('DELETE FROM "mm".blocks WHERE file_path = ANY(%s)', ([_FILE],))]
    whole = _Recorder(snapshot_manifest([_FILE], "s2", None))
    restore_rows_in_tx(whole, "mm", "s2")
    assert [q for q, _ in whole.sent if q.startswith("DELETE")] == ['DELETE FROM "mm".blocks']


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


def test_a_rewind_of_a_claimed_id_with_no_snapshot_keeps_every_row(store: Any, tmp_path: Any) -> None:
    before = _ids(store)
    _set_manifest(store, "20261226-010101", {})
    refusal = _rewind(store, tmp_path, "20261226-010101")
    assert _ids(store) == before and len(before) == 4
    assert "does not say what it covers" in refusal


def test_a_rewind_of_an_older_snapshot_of_one_file_keeps_the_rows_of_the_other_files(store: Any, tmp_path: Any) -> None:
    before = _ids(store)
    manifest = store.snapshot(snap_id="20261201-010101", files_touched=[_FILE])
    _set_manifest(store, "20261201-010101", {k: v for k, v in manifest.items() if k != "scope"})
    refusal = _rewind(store, tmp_path, "20261201-010101")
    assert _ids(store) == before
    assert "does not say what it covers" in refusal


def test_the_step_that_the_refusal_names_makes_an_older_whole_store_snapshot_usable(store: Any, tmp_path: Any) -> None:
    import psycopg

    before = _ids(store)
    manifest = store.snapshot(snap_id="nightly")
    _set_manifest(store, "nightly", {k: v for k, v in manifest.items() if k != "scope"})
    step = _rewind(store, tmp_path, "nightly").split("`")[1]
    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(step)
        conn.execute(f"DELETE FROM {store._schema}.blocks WHERE id = 'D-20261226-003'")
    with restoring(str(tmp_path)):
        store.restore(snap_id="nightly")
    assert _ids(store) == before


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

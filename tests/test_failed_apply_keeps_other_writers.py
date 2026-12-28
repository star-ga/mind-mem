# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (each test takes the imported "folders" fixture as its argument)
"""A failed apply never removes or replaces a record that another writer wrote while it ran.

Up to 5.0.3:

* On Postgres a stale-write refusal inside an apply left its id in the
  apply's landing ledger, so the failed-apply restore took the id for a row
  the apply had created and deleted the record the other writer held.
* On Markdown the failed-apply restore copied each snapshotted file back
  whole, and the failed op's WAL copy rewound its whole target file, so a
  record another door wrote into the same file during the apply was gone.

The other writer runs in a second process. The Postgres legs read
``MIND_MEM_TEST_PG_DSN`` and skip without it.
"""

from __future__ import annotations

import multiprocessing
import os

import pytest
from _older_proposal import without_source_digest
from _write_workers import inbox_drop_worker, other_delete_worker, other_writer_worker
from test_apply_rollback_rows import _apply, _decision, _rows, _seed, _stage, folders  # noqa: F401  (a fixture)
from test_restore_does_not_rewind import restore_rows

from mind_mem import apply_create, apply_engine
from mind_mem.admission import current_admission
from mind_mem.apply_engine import RESTORE_VERB
from mind_mem.block_cas import StaleBlockError, read_for_write, write_unchanged
from mind_mem.block_create import create_block
from mind_mem.governance_gate import get_gate
from mind_mem.record_restore import _segment
from mind_mem.storage import get_block_store

TARGET, OTHER, LANDED, GONE = "D-20261201-001", "D-20261201-002", "D-20261202-001", "D-20261130-001"
EDIT = "edited by the other writer during the apply"


@pytest.fixture(scope="module")
def second_process():
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager, ctx.Pool(1) as pool:
        yield pool, manager


def _raw(path: str, block_id: str) -> object:
    """The stored bytes of one record: its Postgres row, or its text in the Markdown file."""
    from mind_mem.rollback_rows import _postgres_target

    target = _postgres_target(get_block_store(path))
    if target is None:
        with open(os.path.join(path, "decisions", "DECISIONS.md"), encoding="utf-8") as handle:
            return _segment(handle.read(), block_id)
    import psycopg

    sql = f"SELECT content, metadata::text, file_path, active, updated_at FROM {target._schema}.blocks WHERE id = %s"
    with psycopg.connect(os.environ["MIND_MEM_TEST_PG_DSN"]) as conn:
        return conn.execute(sql, (block_id,)).fetchone()


def _race(monkeypatch, path: str, pool, when) -> dict:
    """After the apply reads TARGET (and *when* holds for the read), the second process rewrites it."""
    seen: dict = {}
    real = apply_engine.read_for_write

    def racing(store, block_id):
        got = real(store, block_id)
        if block_id == TARGET and not seen and when(got[0]):
            pool.apply(other_writer_worker, ((path, {**got[0], "Rationale": EDIT}),))
            seen["raw"] = _raw(path, TARGET)
        return got

    monkeypatch.setattr(apply_engine, "read_for_write", racing)
    return seen


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_stale_refusal_stops_the_apply_before_any_write_and_keeps_the_other_writers_record(folders, second_process, monkeypatch):
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    before = _rows(path)
    creates: list = []
    real_create = apply_create.create_new_blocks
    monkeypatch.setattr(apply_create, "create_new_blocks", lambda *a, **k: creates.append(a) or real_create(*a, **k))
    seen = _race(monkeypatch, path, second_process[0], lambda block: True)
    ok, message = _apply(path, proposal_id)
    assert not ok and "changed after it was read" in message, message
    assert creates == [], "the apply wrote its successor before the stale refusal"
    assert _raw(path, TARGET) == seen["raw"], "the rollback replaced or removed the other writer's record"
    after = _rows(path)
    assert after.pop(TARGET) != before.pop(TARGET) and after == before and new_id not in after


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_refused_rewrite_of_a_record_the_apply_wrote_keeps_the_other_writers_record(folders, second_process, monkeypatch):
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    without_source_digest(path, proposal_id)  # older form: what is tested here comes after the check of the source
    real_exec = apply_engine.execute_op

    def first_write_then_op(ws, op, *, store=None):  # a two-op proposal: the apply writes TARGET, then rewrites it
        if op.get("op") == "supersede_decision":
            first = {"op": "update_field", "file": op["file"], "target": TARGET, "field": "Rationale", "value": "the apply's write"}
            assert real_exec(ws, first, store=store)[0]
        return real_exec(ws, op, store=store)

    monkeypatch.setattr(apply_engine, "execute_op", first_write_then_op)
    seen = _race(monkeypatch, path, second_process[0], lambda block: block.get("Rationale") == "the apply's write")
    ok, message = _apply(path, proposal_id)
    assert not ok and "changed after it was read" in message, message
    assert _raw(path, TARGET) == seen["raw"], "the rollback put back the before-image over the other writer's record"
    assert new_id not in _rows(path)


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_refused_write_leaves_no_landing(folders):
    path = folders[0]
    store = get_block_store(path)
    with get_gate(path).admit_proposal(proposal_id="P-TEST", content="[]", actor="test"):
        if len(folders) == 2:  # Postgres: the stale check refuses inside write_block, after the admission
            block, _seen = read_for_write(store, TARGET)
            with pytest.raises(StaleBlockError):
                write_unchanged(store, {**block, "Rationale": "stale"}, "0" * 32)
        else:  # Markdown: write_block refuses after the admission (no corpus file for the prefix)
            with pytest.raises(ValueError):
                store.write_block(_decision("ZZ-20261201-001", "No corpus file holds this prefix."))
            with pytest.raises(ValueError):  # a create-only write refused after its claim
                create_block(store, _decision("ZZ-20261201-002", "No corpus file holds this prefix."))
        assert current_admission().landings.block_ids == (), "a refused write stayed in the ledger as a landing"


def _post_check_then(monkeypatch, other) -> None:
    real, calls = apply_engine.check_preconditions, []

    def post_check_fails(ws):
        calls.append(ws)
        if len(calls) == 1:
            return real(ws)
        other()
        return False, ["FAIL: planted post-check failure"]

    monkeypatch.setattr(apply_engine, "check_preconditions", post_check_fails)


@pytest.mark.parametrize("folders", ["markdown", "postgres"], indirect=True)
def test_a_record_another_door_writes_into_the_same_file_during_the_apply_survives_the_rollback(folders, second_process, monkeypatch):
    path = folders[0]
    _seed(path, [(GONE, "A decision another door removes while the apply runs.")])
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    before, seen = _rows(path, rewritten=TARGET), {}
    pool = second_process[0]

    def other() -> None:  # a new record, an edit and a removal of records the apply does not touch, in the apply's file
        pool.apply(other_writer_worker, ((path, _decision(LANDED, "Landed by another door while the apply ran.")),))
        pool.apply(other_writer_worker, ((path, {**_decision(OTHER, "The bravo service uses plan 2."), "Rationale": EDIT}),))
        assert pool.apply(other_delete_worker, ((path, GONE),))
        seen.update({bid: _raw(path, bid) for bid in (LANDED, OTHER, GONE)})

    _post_check_then(monkeypatch, other)
    ok, message = _apply(path, proposal_id)
    assert not ok and "Post-checks failed" in message, message
    assert {bid: _raw(path, bid) for bid in (LANDED, OTHER, GONE)} == seen, "the rollback undid another door's write"
    assert seen[GONE] is None, "control: the other door's removal ran"
    after = _rows(path, rewritten=TARGET)
    assert new_id not in after and after[TARGET] == before[TARGET], "the apply's own writes were not taken back"
    if len(folders) == 1:  # the RESTORE record reads record ids from the files (a Postgres row has none)
        withdrawn = restore_rows(path, RESTORE_VERB)[-1]["metadata"]["withdrawn_block_ids"]
        assert new_id in withdrawn and LANDED not in withdrawn, f"the RESTORE record names a kept record as withdrawn: {withdrawn}"


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_a_file_another_door_creates_during_the_apply_survives_the_rollback(folders, second_process, monkeypatch, tmp_path):
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    drop = tmp_path / "notes.txt"
    drop.write_text("A drop that lands while the apply runs.", encoding="utf-8")
    pool, manager = second_process
    landed: list[str] = []
    _post_check_then(monkeypatch, lambda: landed.append(pool.apply(inbox_drop_worker, ((path, str(drop), manager.Barrier(1)),))))
    assert not os.path.isfile(os.path.join(path, "memory", "INBOX.md"))
    assert not _apply(path, proposal_id)[0]
    assert get_block_store(path).get_by_id(landed[0]) is not None, "the rollback removed the file another door created"
    assert new_id not in _rows(path)


@pytest.mark.parametrize("folders", ["markdown"], indirect=True)
def test_a_record_a_direct_file_op_of_the_apply_inserted_goes_back(folders, monkeypatch):
    path = folders[0]
    proposal_id, new_id = _stage(path, TARGET, "alpha")
    with open(os.path.join(path, "decisions", "DECISIONS.md"), "rb") as handle:
        before = handle.read()
    real_exec = apply_engine.execute_op
    inserted = "[D-20261205-077]\nStatement: Inserted by a direct file op of the apply.\nStatus: active\n"

    def insert_then_op(ws, op, *, store=None):  # a two-op proposal: a direct file op, then the supersede
        if op.get("op") == "supersede_decision":
            assert real_exec(ws, {"op": "insert_after_block", "file": op["file"], "target": TARGET, "patch": inserted}, store=store)[0]
        return real_exec(ws, op, store=store)

    monkeypatch.setattr(apply_engine, "execute_op", insert_then_op)
    _post_check_then(monkeypatch, lambda: None)
    assert not _apply(path, proposal_id)[0]
    assert "D-20261205-077" not in _rows(path) and new_id not in _rows(path), "the failed apply's file-op record stayed"
    with open(os.path.join(path, "decisions", "DECISIONS.md"), "rb") as handle:
        assert handle.read() == before


_WRITE_BLOCKS = {
    "src/mind_mem/block_store.py": "MarkdownBlockStore",
    "src/mind_mem/block_store_postgres.py": "PostgresBlockStore",
    "src/mind_mem/block_store_encrypted.py": "EncryptedBlockStore",
    "src/mind_mem/block_store_postgres_replica.py": "ReplicatedPostgresBlockStore",
    "src/mind_mem/storage/sharded_pg.py": "ShardedPostgresBlockStore",
}


@pytest.mark.parametrize("rel", sorted(_WRITE_BLOCKS))
def test_every_store_write_takes_back_the_landing_of_a_refused_write(rel):
    """Each ``write_block`` that admits (the wrappers admit too) is wrapped by ``undo_landing_on_error``."""
    import ast

    root = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(root, rel), encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == _WRITE_BLOCKS[rel])
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "write_block")
    assert "undo_landing_on_error" in {getattr(d, "id", "") for d in method.decorator_list}, f"{rel}: write_block is not wrapped"

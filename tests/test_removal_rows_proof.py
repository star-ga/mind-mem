# Copyright 2026 STARGA, Inc.
"""A removal row is written later only when the journal proves which delete took the block. Everything else is a note."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from _ended import run_until
from test_removal_rows import _DSN, DELETE, ONE, ROW, THREE, TWO, _delete, _named, _rows, _with_blocks, _write

from mind_mem import mm_cli, removal_rows  # noqa: F401 — it reads the hour of a step before a test changes it
from mind_mem.governance_gate import GovernanceGate, evict_gate, get_gate
from mind_mem.init_workspace import init
from mind_mem.verify_cli import EXIT_REMOVAL, verify_workspace


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    yield _with_blocks(path)
    evict_gate(path)


@pytest.fixture
def nodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, str]]:
    """Two workspaces with ledgers of their own on one PostgreSQL schema."""
    if not _DSN:
        pytest.skip("MIND_MEM_TEST_PG_DSN not set; no Postgres available")
    psycopg = pytest.importorskip("psycopg")
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    schema = f"rn_{uuid.uuid4().hex[:10]}"
    paths = tuple(str(tmp_path / name) for name in ("a", "b"))
    for path in paths:
        os.makedirs(path)
        init(path, backend="postgres", dsn=_DSN, schema=schema)
    yield paths  # type: ignore[misc]
    for path in paths:
        evict_gate(path)
    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _older(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """The deletes of this context write what 5.0.7 wrote: no owner and no ids in the row, no id in the journal."""
    admit, mint = GovernanceGate.admit, GovernanceGate._mint_delete

    def plain(self, *args, metadata=None, **kwargs):
        kept = {k: v for k, v in (metadata or {}).items() if k not in ("admission_evidence_id", "covers", "scope_owner")}
        return admit(self, *args, metadata=kept, **kwargs)

    def unnamed(self, *args, **kwargs):
        from dataclasses import replace

        return replace(mint(self, *args, **kwargs), evidence_id="")

    monkeypatch.setattr(GovernanceGate, "admit", plain)
    monkeypatch.setattr(GovernanceGate, "_mint_delete", unnamed)
    return monkeypatch


def _removals(ws: str, capsys: pytest.CaptureFixture[str]) -> dict:
    capsys.readouterr()
    assert mm_cli.main(["anchor", ws, "--removals", "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_a_delete_of_another_node_is_never_taken_for_one_of_this_node(nodes, capsys) -> None:
    a, b = nodes
    assert _delete(a, ONE) is False  # nothing is there yet
    _write(b, ONE)
    assert _delete(b, ONE) is True
    for _ in range(2):
        assert _delete(a, ONE) is False
    assert _rows(a) == []
    assert _removals(a, capsys)["removal_rows_written"] == 0 and _rows(a) == []
    verdict = verify_workspace(a)
    assert verdict.checks["removal_rows"] and verdict.exit_code != EXIT_REMOVAL
    assert verdict.details["removal_rows"]["not_compared"] == 1 and "were not compared" in "".join(verdict.messages)
    assert _named(b) == (True, 0) and len(_rows(b)) == 1


def test_an_old_batch_that_removed_nothing_takes_no_later_delete(nodes, monkeypatch, capsys) -> None:
    a, b = nodes
    with monkeypatch.context() as patch:
        _older(patch)
        with get_gate(a).admit_delete_batch("clear-old", [TWO, THREE], rationale="test"):
            pass
    monkeypatch.setattr("mind_mem.step_owner.LONGEST_STEP", timedelta(0))
    _write(b, ONE)
    _delete(b, ONE)
    assert _named(a) == (True, 0) and _removals(a, capsys)["removal_rows_written"] == 0 and _rows(a) == []


def test_a_stopped_delete_of_an_older_release_is_a_note_and_never_a_row(ws: str, monkeypatch, capsys) -> None:
    def stopped(*_args: object, **_kwargs: object) -> None:
        raise OSError("stopped")

    with monkeypatch.context() as patch:
        _older(patch)
        patch.setattr(GovernanceGate, "_record_removals", stopped)
        with pytest.raises(Exception, match="stopped"):
            _delete(ws, ONE)
    monkeypatch.setattr("mind_mem.step_owner.LONGEST_STEP", timedelta(0))
    assert '"admission"' not in Path(ws, "memory", "deleted_blocks.jsonl").read_text(encoding="utf-8")
    assert _delete(ws, ONE) is False and _rows(ws) == []
    out = _removals(ws, capsys)
    assert out == {"removal_rows_written": 0, "not_known": [ONE]} and _rows(ws) == []
    verdict = verify_workspace(ws)
    assert verdict.checks["removal_rows"] and verdict.details["removal_rows"]["not_known"] == 1
    assert ONE not in "".join(verdict.messages)


def test_a_block_that_another_hand_took_out_is_not_known(ws: str, capsys) -> None:
    run_until("mind_mem.block_store:_atomic_write", DELETE, ws, ONE)
    path = Path(ws, "decisions", "DECISIONS.md")
    text = path.read_text(encoding="utf-8")
    start = text.index(f"[{ONE}]")
    path.write_text(text[:start] + text[text.index(f"[{TWO}]") :], encoding="utf-8")
    assert _delete(ws, ONE) is False and _rows(ws) == []
    assert _removals(ws, capsys) == {"removal_rows_written": 0, "not_known": [ONE]}
    verdict = verify_workspace(ws)
    assert _rows(ws) == [] and verdict.checks["removal_rows"] and not verdict.checks["landed_text"], "the alarm of the hand edit stays"


def test_a_proven_row_does_not_hide_a_later_edit_by_hand(ws: str, capsys) -> None:
    run_until(ROW, DELETE, ws, ONE)
    _write(ws, ONE)
    path = Path(ws, "decisions", "DECISIONS.md")
    text = path.read_text(encoding="utf-8")
    path.write_text(text[: text.index(f"[{ONE}]")], encoding="utf-8")
    assert _removals(ws, capsys)["removal_rows_written"] == 1
    assert not verify_workspace(ws).checks["landed_text"]


def test_the_switch_for_the_rows_admits_no_other_text(ws: str, capsys) -> None:
    run_until(ROW, DELETE, ws, ONE)
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write("\n[D-20261201-099]\nDate: 2026-12-01\nStatus: active\nStatement: by hand\n\n---\n")
    assert "`mm anchor --removals`" in "".join(verify_workspace(ws).messages)
    assert _removals(ws, capsys) == {"removal_rows_written": 1, "not_known": []}
    assert verify_workspace(ws).details["unanchored_blocks"]["unanchored"] == 1
    assert mm_cli.main(["anchor", ws, "--apply", "--json"]) == 0
    assert "removal_rows_written" not in json.loads(capsys.readouterr().out)
    assert verify_workspace(ws).details["unanchored_blocks"]["unanchored"] == 0


def test_a_journal_that_does_not_answer_ends_no_command(ws: str, monkeypatch, capsys) -> None:
    _delete(ws, "D-20261201-999")

    def closed(*_args: object, **_kwargs: object) -> None:
        raise TimeoutError("no answer of db.internal")

    monkeypatch.setattr("mind_mem.removal_rows.read_journal", closed)
    capsys.readouterr()
    assert mm_cli.main(["anchor", ws]) == 0
    said = capsys.readouterr().out
    assert "can not be read (TimeoutError)" in said and "db.internal" not in said
    assert mm_cli.main(["anchor", ws, "--apply"]) == 0
    assert mm_cli.main(["anchor", ws, "--removals"]) == 1


def test_no_store_is_made_and_no_journal_is_read_with_no_open_delete_of_the_id(ws: str, monkeypatch) -> None:

    _delete(ws, ONE)
    rows = removal_rows._evidence_rows(ws)
    never = pytest.fail
    assert removal_rows.find(ws, lambda: never("a second store"), rows) == removal_rows.RemovalReport()
    _delete(ws, "D-20261201-999")
    rows = removal_rows._evidence_rows(ws)
    assert removal_rows.find(ws, lambda: never("a second store"), rows, [TWO]) == removal_rows.RemovalReport()
    with pytest.raises(pytest.fail.Exception, match="a second store"):
        removal_rows.find(ws, lambda: never("a second store"), rows, ["D-20261201-999"])


def test_a_delete_door_that_reads_no_record_does_not_call_an_encrypted_store() -> None:
    from mind_mem.block_cas import delete_unchanged

    class Store:
        _inner = None  # as the encrypted store: it holds the one of the plain files

        def delete_block(self, _bid: str) -> bool:
            raise AssertionError("the store was called")

    assert delete_unchanged(Store(), {ONE: ""}).missing == (ONE,)


@pytest.fixture
def not_the_owner(nodes: tuple[str, str]) -> Iterator[tuple[str, str, str]]:
    """The tables of 5.0.7, and a workspace whose database user may use them and may not change them."""
    import psycopg

    owner, other = nodes
    schema = json.loads(Path(owner, "mind-mem.json").read_text(encoding="utf-8"))["block_store"]["schema"]
    _write(owner, ONE, TWO, THREE)
    user, word = f"app_{uuid.uuid4().hex[:8]}", uuid.uuid4().hex  # a server that asks each user for a password gets one
    with psycopg.connect(_DSN, autocommit=True) as conn:
        conn.execute(f"ALTER TABLE {schema}.deleted_blocks DROP COLUMN admission_id")
        conn.execute(psycopg.sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(psycopg.sql.Identifier(user), psycopg.sql.Literal(word)))
        conn.execute(f"GRANT USAGE ON SCHEMA {schema} TO {user}")
        conn.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA {schema} TO {user}")
        conn.execute(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA {schema} TO {user}")
        config = Path(other, "mind-mem.json")
        data = json.loads(config.read_text(encoding="utf-8"))
        info = psycopg.conninfo.conninfo_to_dict(_DSN)
        data["block_store"]["dsn"] = psycopg.conninfo.make_conninfo(**{**info, "user": user, "password": word})
        config.write_text(json.dumps(data), encoding="utf-8")
        yield owner, other, schema
        conn.execute(f"DROP OWNED BY {user}")
        conn.execute(f"DROP ROLE {user}")


def test_a_user_that_does_not_own_the_tables_writes_and_deletes_as_before(not_the_owner: tuple[str, str, str]) -> None:
    import psycopg

    from mind_mem.deletion_journal import read_journal
    from mind_mem.storage import get_block_store

    owner, other, schema = not_the_owner
    _write(other, "D-20261201-009")
    assert _delete(other, ONE) and _delete(other, TWO)
    entries = read_journal(other, get_block_store(other), since=datetime.now(timezone.utc) - timedelta(hours=1))
    assert [(entry.block_id, entry.admission) for entry in entries] == [(ONE, ""), (TWO, "")], "a table of 5.0.7 is read too"
    evict_gate(owner)
    _write(owner, "D-20261201-008")  # the owner brings the column
    with psycopg.connect(_DSN) as conn:
        assert _delete(other, THREE)
        found = conn.execute(f"SELECT block_id, admission_id IS NOT NULL FROM {schema}.deleted_blocks ORDER BY deleted_at").fetchall()
    assert found == [(ONE, False), (TWO, False), (THREE, True)]

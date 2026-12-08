"""Read-after-write on a replicated block store whose replica is behind the primary (fakes, no Postgres).

A door that writes through ``ReplicatedPostgresBlockStore`` and then reads the
record back must see its own write: the readback, the digest a read-change-write
expects and the holder of a taken id come from the primary. A reader that has no
write of its own to check still gets the replica's copy, which can be older.
The live-database twin is ``test_postgres_replica_read_after_write_live.py``.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import pytest

from mind_mem import block_cas, block_create
from mind_mem.block_cas import StaleBlockError
from mind_mem.block_create import WriteVerificationError
from mind_mem.governance_gate import get_gate
from mind_mem.migrate_copy import copy_blocks


class _Server:
    """One Postgres server: the primary's rows, and the older copy a replica serves until it ``catch_up``."""

    def __init__(self) -> None:
        self.primary: dict[str, dict[str, Any]] = {}
        self.replica: dict[str, dict[str, Any]] = {}
        self.drop_writes = False
        self.drop_deletes = False  # a delete that reports removed and leaves the row
        self.standby_refuses_ddl = False  # a hot standby: any CREATE fails
        self.tamper: dict[str, Any] = {}

    def catch_up(self) -> None:
        self.replica = {k: dict(v) for k, v in self.primary.items()}


class _FakePg:
    """Stands in for ``PostgresBlockStore``: the primary writes ``server.primary``, a replica reads ``server.replica``."""

    def __init__(self, dsn: str, server: _Server, **_: Any) -> None:
        self._is_primary = "primary" in dsn
        self._server = server
        self._schema_ready = self._is_primary  # a replica adopts the flag; it must never run DDL itself
        self._has_vector = False
        self.ddl_runs = 0

    def _ensure_schema(self) -> None:
        if not self._is_primary and self._server.standby_refuses_ddl:
            raise RuntimeError("cannot execute CREATE SCHEMA in a read-only transaction")
        self.ddl_runs += 1
        self._schema_ready = True

    def _rows(self) -> dict[str, dict[str, Any]]:
        if not self._schema_ready:
            self._ensure_schema()
        return self._server.primary if self._is_primary else self._server.replica

    def get_by_id(self, block_id: str) -> dict[str, Any] | None:
        row = self._rows().get(block_id)
        return dict(row) if row is not None else None

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows().values()]

    def write_block(self, block: dict[str, Any], *, embedding: Any = None) -> str:
        if not self._server.drop_writes:
            self._server.primary[str(block["_id"])] = {**block, **self._server.tamper}
        return str(block["_id"])

    def delete_block(self, block_id: str) -> bool:
        if self._server.drop_deletes:
            return block_id in self._server.primary
        return self._server.primary.pop(block_id, None) is not None


@pytest.fixture
def server() -> Iterator[_Server]:
    yield _Server()


@pytest.fixture
def store(server: _Server, admitted: None) -> Iterator[Any]:
    from mind_mem.block_store_postgres_replica import ReplicatedPostgresBlockStore

    with patch("mind_mem.block_store_postgres_replica.PostgresBlockStore", lambda dsn, **kw: _FakePg(dsn, server, **kw)):
        yield ReplicatedPostgresBlockStore("postgresql://primary/db", ["postgresql://replica/db"])


def _blk(n: int, **extra: Any) -> dict[str, Any]:
    return {"_id": f"D-20261207-{n:03d}", "_source_file": "decisions/DECISIONS.md", "Statement": f"s{n}", "Status": "active", **extra}


class TestAGoodWriteIsNotRefusedWhileTheReplicaIsBehind:
    def test_create_verified(self, store: Any, server: _Server) -> None:
        digest = block_create.create_verified(store, _blk(1))
        assert digest and server.replica == {}, "positive control failed: the replica must be behind the primary"

    def test_land_batch(self, store: Any, server: _Server) -> None:
        landed = block_create.land_batch(store, [1], lambda p: [(1, _blk(2))], lambda ids: contextlib.nullcontext())
        assert [b["_id"] for b in landed] == ["D-20261207-002"] and server.replica == {}

    def test_migrate_copy(self, store: Any, server: _Server) -> None:
        result = copy_blocks(store, [_blk(3)])
        assert result.written == ["D-20261207-003"] and not result.errors and server.replica == {}

    def test_create_or_none_finds_the_holder_of_a_taken_id(self, store: Any, server: _Server) -> None:
        block_create.create_verified(store, _blk(4))
        assert block_create.create_or_none(store, _blk(4)) is None and server.replica == {}
        assert block_create.held_now(store, "D-20261207-004") is not None

    def test_read_change_write_expects_the_record_it_just_wrote(self, store: Any, server: _Server) -> None:
        store.write_block(_blk(5))
        block, seen = block_cas.read_for_write(store, "D-20261207-005")
        assert block is not None and seen and server.replica == {}
        block_cas.ensure_unchanged(store, "D-20261207-005", seen)

    def test_delete_door_reads_the_record_it_just_wrote(self, store: Any, server: _Server, tmp_path: Path) -> None:
        store.write_block(_blk(6))
        seen = block_cas.door_read(store, "D-20261207-006")
        with get_gate(str(tmp_path)).admit_delete("D-20261207-006", rationale="unit test removal", actor="pytest"):
            out = block_cas.delete_unchanged(store, {"D-20261207-006": seen})
        assert out.removed == ("D-20261207-006",) and not out.refused


class TestALostWriteIsStillRefused:
    def test_a_dropped_write_is_refused_with_no_lag(self, store: Any, server: _Server) -> None:
        server.drop_writes = True
        server.catch_up()
        with pytest.raises(WriteVerificationError, match="is not in the store"):
            block_create.create_verified(store, _blk(7))

    def test_a_dropped_write_is_refused_while_the_replica_is_behind(self, store: Any, server: _Server) -> None:
        server.drop_writes = True
        with pytest.raises(WriteVerificationError):
            block_create.create_verified(store, _blk(8))

    def test_a_changed_field_is_refused_while_the_replica_is_behind(self, store: Any, server: _Server) -> None:
        server.tamper = {"Statement": "tampered"}
        with pytest.raises(WriteVerificationError, match="different Statement"):
            block_create.create_verified(store, _blk(9))

    def test_a_dropped_copy_is_reported_in_the_receipt(self, store: Any, server: _Server) -> None:
        server.drop_writes = True
        result = copy_blocks(store, [_blk(10)])
        assert not result.written and result.errors and "read-after-write" in result.errors[0]["error"]

    def test_a_record_changed_by_another_writer_is_still_stale(self, store: Any, server: _Server) -> None:
        store.write_block(_blk(11))
        _, seen = block_cas.read_for_write(store, "D-20261207-011")
        server.primary["D-20261207-011"]["Statement"] = "another writer"
        with pytest.raises(StaleBlockError):
            block_cas.ensure_unchanged(store, "D-20261207-011", seen)


class TestAReaderWithNoWriteOfItsOwnMaySeeTheOlderCopy:
    def test_get_by_id_and_get_all_serve_the_replica(self, store: Any, server: _Server) -> None:
        store.write_block(_blk(12))
        assert store.get_by_id("D-20261207-012") is None, "documented: a replica read can be older than a write"
        assert store.get_all() == []
        server.catch_up()
        assert store.get_by_id("D-20261207-012") is not None

    def test_get_by_id_primary_sees_the_write(self, store: Any, server: _Server) -> None:
        store.write_block(_blk(13))
        assert store.get_by_id_primary("D-20261207-013") is not None


class TestTheReplicaIsReadNotJustFellBackTo:
    def test_a_replica_does_not_run_ddl_and_is_served(self, store: Any, server: _Server) -> None:
        server.standby_refuses_ddl = True
        server.primary["D-20261207-014"] = _blk(14)
        server.catch_up()
        assert store.get_by_id("D-20261207-014") is not None
        replica = store._replicas[0].store
        assert replica._schema_ready and store._replicas[0].failure_count == 0, "the read fell back: the replica ran DDL"


class TestUpdateAndDeleteReadTheirOwnWrite:
    """``write_unchanged`` and ``delete_unchanged`` check the primary AFTER the write, not only before it."""

    def _seed(self, store: Any, n: int) -> tuple[dict[str, Any], str]:
        store.write_block(_blk(n))
        block, seen = block_cas.read_for_write(store, f"D-20261207-{n:03d}")
        assert block is not None
        return {**block, "Statement": f"updated {n}"}, seen

    def test_a_correct_update_under_replica_lag_is_not_refused(self, store: Any, server: _Server) -> None:
        new, seen = self._seed(store, 20)
        assert block_cas.write_unchanged(store, new, seen) == "D-20261207-020"
        assert server.primary["D-20261207-020"]["Statement"] == "updated 20" and server.replica == {}

    def test_a_dropped_update_is_refused(self, store: Any, server: _Server) -> None:
        new, seen = self._seed(store, 21)
        server.drop_writes = True
        with pytest.raises(WriteVerificationError, match="different Statement"):
            block_cas.write_unchanged(store, new, seen)
        assert server.primary["D-20261207-021"]["Statement"] == "s21"

    def test_a_changed_field_is_refused(self, store: Any, server: _Server) -> None:
        new, seen = self._seed(store, 22)
        server.tamper = {"Statement": "tampered"}
        with pytest.raises(WriteVerificationError, match="different Statement"):
            block_cas.write_unchanged(store, new, seen)

    def test_a_stale_write_is_still_stale_not_a_verification_error(self, store: Any, server: _Server) -> None:
        new, seen = self._seed(store, 23)
        server.primary["D-20261207-023"]["Statement"] = "another writer"
        with pytest.raises(StaleBlockError):
            block_cas.write_unchanged(store, new, seen)

    def test_a_correct_delete_under_replica_lag_is_not_refused(self, store: Any, server: _Server, tmp_path: Path) -> None:
        _, seen = self._seed(store, 24)
        with get_gate(str(tmp_path)).admit_delete("D-20261207-024", rationale="unit test removal", actor="pytest"):
            out = block_cas.delete_unchanged(store, {"D-20261207-024": seen})
        assert out.removed == ("D-20261207-024",) and "D-20261207-024" not in server.primary

    def test_a_dropped_delete_is_refused(self, store: Any, server: _Server, tmp_path: Path) -> None:
        _, seen = self._seed(store, 25)
        server.drop_deletes = True
        with get_gate(str(tmp_path)).admit_delete("D-20261207-025", rationale="unit test removal", actor="pytest"):
            with pytest.raises(WriteVerificationError, match="still in the store"):
                block_cas.delete_unchanged(store, {"D-20261207-025": seen})
        assert "D-20261207-025" in server.primary

    def test_a_dropped_delete_in_a_batch_names_the_ids_already_removed(self, store: Any, server: _Server, tmp_path: Path) -> None:
        _, first = self._seed(store, 27)
        _, second = self._seed(store, 28)
        real_delete = store.delete_block

        def delete_then_drop(block_id: str) -> Any:
            done = real_delete(block_id)
            server.drop_deletes = True  # every later delete in the batch reports removed and leaves the row
            return done

        ids = ["D-20261207-027", "D-20261207-028"]
        with patch.object(store, "delete_block", delete_then_drop):
            with get_gate(str(tmp_path)).admit_delete_batch("batch-027-028", ids, rationale="unit test removal", actor="pytest"):
                with pytest.raises(WriteVerificationError, match=r"already removed in this call: \['D-20261207-027'\]"):
                    block_cas.delete_unchanged(store, {"D-20261207-027": first, "D-20261207-028": second})
        assert "D-20261207-027" not in server.primary and "D-20261207-028" in server.primary

    def test_a_delete_of_an_absent_record_is_reported_missing(self, store: Any, tmp_path: Path) -> None:
        with get_gate(str(tmp_path)).admit_delete("D-20261207-026", rationale="unit test removal", actor="pytest"):
            out = block_cas.delete_unchanged(store, {"D-20261207-026": ""})
        assert out.missing == ("D-20261207-026",)


class TestClosedSlotValidationSeesTheJustLandedRecord:
    def test_get_all_current_reads_the_primary(self, store: Any, server: _Server) -> None:
        from mind_mem.read_own_write import get_all_current

        store.write_block(_blk(30))
        assert store.get_all(active_only=True) == [], "positive control failed: the replica must be behind"
        assert [b["_id"] for b in get_all_current(store, active_only=True)] == ["D-20261207-030"]

    def test_append_block_validation_gets_the_primary_list(self, store: Any, server: _Server, tmp_path: Path) -> None:
        from mind_mem import apply_engine

        store.write_block(_blk(31))
        seen: list[list[str]] = []

        def spy(ws: str, blocks: Any, *, active_blocks: Any, target: Any = None) -> None:
            seen.append([str(b["_id"]) for b in active_blocks])

        patch_target = "mind_mem.closed_slots._validate_slot_payload"
        with patch(patch_target, spy):
            ok, _ = apply_engine._op_append_block(
                "decisions/DECISIONS.md", {"patch": "[D-20261207-032]\nStatement: x\nStatus: active\n"}, store, str(tmp_path)
            )
        assert ok and seen == [["D-20261207-031"]]

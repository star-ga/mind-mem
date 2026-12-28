"""Read-after-write on a replicated block store whose replica is behind the primary (fakes, no Postgres).

A door that writes through ``ReplicatedPostgresBlockStore`` and then reads the
record back must see its own write: the readback, the digest a read-change-write
expects and the holder of a taken id come from the primary. A reader that has no
write of its own to check still gets the replica's copy, which can be older.
The live-database twin is ``test_postgres_replica_read_after_write_live.py``.
"""

from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import pytest

from mind_mem import block_cas, block_create
from mind_mem.block_cas import StaleBlockError
from mind_mem.block_create import WriteVerificationError
from mind_mem.governance_gate import get_gate
from mind_mem.migrate_copy import copy_blocks
from mind_mem.write_version import note_clock, note_row_write


class _Db:
    """The one row a Postgres statement answers with: the connection or cursor that ``write_version`` queries."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def execute(self, *_: Any) -> "_Db":
        return self

    def fetchone(self) -> tuple[Any] | None:
        return None if self.value is None else (self.value,)


class _Server:
    """One Postgres server: the primary's rows, and the older copy a replica serves until it ``catch_up``."""

    def __init__(self) -> None:
        self.primary: dict[str, dict[str, Any]] = {}
        self.replica: dict[str, dict[str, Any]] = {}
        self.drop_writes = False
        self.drop_deletes = False  # a delete that reports removed and leaves the row
        self.standby_refuses_ddl = False  # a hot standby: any CREATE fails
        self.tamper: dict[str, Any] = {}
        self.primary_has_vector = False
        self.primary_schema_pending = False  # the primary has not run its DDL yet
        self.primary_ddl_fails = False
        self.writes = 0
        self.clock = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
        self.after_write: Any = None  # another door's write, made just after ours returned
        self.after_delete: Any = None

    def tick(self) -> datetime:
        """The database time of the next statement (``now()``): later than every row written before."""
        self.clock += timedelta(seconds=1)
        return self.clock

    def stamp(self, block: dict[str, Any]) -> dict[str, Any]:
        return {**block, "_updated_at": str(self.tick())}

    def catch_up(self) -> None:
        self.replica = {k: dict(v) for k, v in self.primary.items()}


class _FakePg:
    """Stands in for ``PostgresBlockStore``: the primary writes ``server.primary``, a replica reads ``server.replica``."""

    def __init__(self, dsn: str, server: _Server, **_: Any) -> None:
        self._is_primary = "primary" in dsn
        self._server = server
        self._schema_ready = self._is_primary and not server.primary_schema_pending  # a replica adopts it; it never runs DDL
        self._has_vector = server.primary_has_vector and self._is_primary
        self.ddl_runs = 0

    def _ensure_schema(self) -> None:
        if self._is_primary and self._server.primary_ddl_fails:
            raise RuntimeError("primary: connection refused")
        if not self._is_primary and self._server.standby_refuses_ddl:
            raise RuntimeError("cannot execute CREATE SCHEMA in a read-only transaction")
        self.ddl_runs += 1
        self._schema_ready = True

    def _ensure_readable(self) -> None:
        if not self._schema_ready:
            self._ensure_schema()

    def _rows(self) -> dict[str, dict[str, Any]]:
        self._ensure_readable()
        return self._server.primary if self._is_primary else self._server.replica

    def get_by_id(self, block_id: str) -> dict[str, Any] | None:
        row = self._rows().get(block_id)
        return dict(row) if row is not None else None

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows().values()]

    def write_block(self, block: dict[str, Any], *, embedding: Any = None) -> str:
        server, block_id = self._server, str(block["_id"])
        server.writes += 1
        if not server.drop_writes:
            server.primary[block_id] = server.stamp({**block, **server.tamper})
        held = server.primary.get(block_id)  # a dropped write leaves the row as it was: its time is not ours
        note_row_write(_Db(held and held["_updated_at"] and datetime.fromisoformat(held["_updated_at"])), "SELECT updated_at", block_id)
        if server.after_write is not None:
            server.after_write(block_id)
        return block_id

    def delete_block(self, block_id: str) -> bool:
        server = self._server
        note_clock(_Db(server.tick()))
        done = block_id in server.primary if server.drop_deletes else server.primary.pop(block_id, None) is not None
        if server.after_delete is not None:
            server.after_delete(block_id)
        return done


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


class TestAWriteThatAnotherDoorReplacedLaterIsNotALostWrite:
    """The Postgres readback runs outside any lock: a LATER write of another door must not refuse ours."""

    def _seed(self, store: Any, n: int) -> tuple[dict[str, Any], str]:
        store.write_block(_blk(n))
        block, seen = block_cas.read_for_write(store, f"D-20261207-{n:03d}")
        assert block is not None
        return {**block, "Statement": f"updated {n}"}, seen

    def test_an_update_replaced_by_a_later_write_is_not_refused(self, store: Any, server: _Server) -> None:
        new, seen = self._seed(store, 40)

        def other_door(block_id: str) -> None:
            server.primary[block_id] = server.stamp({**server.primary[block_id], "Statement": "another door, later"})

        server.after_write = other_door
        assert block_cas.write_unchanged(store, new, seen) == "D-20261207-040"
        assert server.primary["D-20261207-040"]["Statement"] == "another door, later"

    def test_a_dropped_update_is_still_refused_with_a_version_noted(self, store: Any, server: _Server) -> None:
        new, seen = self._seed(store, 41)
        server.drop_writes = True
        with pytest.raises(WriteVerificationError, match="different Statement"):
            block_cas.write_unchanged(store, new, seen)

    def test_a_row_from_before_our_write_is_not_a_later_write(self, store: Any, server: _Server) -> None:
        new, seen = self._seed(store, 42)
        server.tamper = {"Statement": "tampered", "_updated_at": str(server.clock - timedelta(days=1))}  # older than ours
        with pytest.raises(WriteVerificationError, match="different Statement"):
            block_cas.write_unchanged(store, new, seen)

    def test_a_dropped_update_then_a_stamp_only_touch_is_refused(self, store: Any, server: _Server) -> None:
        new, seen = self._seed(store, 45)
        server.drop_writes = True

        def stamp_only(block_id: str) -> None:  # an embedding backfill: a later stamp, the same content
            server.primary[block_id] = server.stamp(server.primary[block_id])

        server.after_write = stamp_only
        with pytest.raises(WriteVerificationError, match="different Statement"):
            block_cas.write_unchanged(store, new, seen)

    def test_a_delete_followed_by_a_later_create_is_not_refused(self, store: Any, server: _Server, tmp_path: Path) -> None:
        _, seen = self._seed(store, 43)

        def recreated(block_id: str) -> None:
            server.primary[block_id] = server.stamp(_blk(43, Statement="made again by another door"))

        server.after_delete = recreated
        with get_gate(str(tmp_path)).admit_delete("D-20261207-043", rationale="unit test removal", actor="pytest"):
            out = block_cas.delete_unchanged(store, {"D-20261207-043": seen})
        assert out.removed == ("D-20261207-043",) and "D-20261207-043" in server.primary

    def test_a_dropped_delete_then_a_stamp_only_touch_is_refused(self, store: Any, server: _Server, tmp_path: Path) -> None:
        _, seen = self._seed(store, 46)
        server.drop_deletes = True

        def stamp_only(block_id: str) -> None:  # the row we meant to delete, touched later with the same content
            server.primary[block_id] = server.stamp(server.primary[block_id])

        server.after_delete = stamp_only
        with get_gate(str(tmp_path)).admit_delete("D-20261207-046", rationale="unit test removal", actor="pytest"):
            with pytest.raises(WriteVerificationError, match="still in the store"):
                block_cas.delete_unchanged(store, {"D-20261207-046": seen})

    def test_a_dropped_delete_is_still_refused_with_a_clock_noted(self, store: Any, server: _Server, tmp_path: Path) -> None:
        _, seen = self._seed(store, 44)
        server.drop_deletes = True
        with get_gate(str(tmp_path)).admit_delete("D-20261207-044", rationale="unit test removal", actor="pytest"):
            with pytest.raises(WriteVerificationError, match="still in the store"):
                block_cas.delete_unchanged(store, {"D-20261207-044": seen})

    def test_a_store_that_notes_no_time_keeps_the_strict_check(self, store: Any, server: _Server) -> None:
        from mind_mem.write_version import collecting, note_row_write

        note_row_write(_Db(datetime.now(timezone.utc)), "SELECT updated_at", "x")  # no sink open: nothing is queried or kept
        with collecting() as version:
            assert version["at"] is None


class TestTheReplicaStoreAdoptsThePrimarySchema:
    def test_the_vector_flag_of_the_primary_is_adopted(self, store: Any, server: _Server) -> None:
        server.primary_has_vector = True
        store._primary._has_vector = True
        server.primary["D-20261207-050"] = _blk(50)
        server.catch_up()
        assert store.get_by_id("D-20261207-050") is not None
        assert store._replicas[0].store._has_vector is True

    def test_the_primary_runs_its_own_ddl_before_the_replica_adopts_its_schema(self, store: Any, server: _Server) -> None:
        server.primary_schema_pending = True
        store._primary._schema_ready = False
        server.primary["D-20261207-051"] = _blk(51)
        server.catch_up()
        assert store.get_by_id("D-20261207-051") is not None
        assert store._primary.ddl_runs == 1 and store._replicas[0].store.ddl_runs == 0

    def test_a_primary_failure_is_not_charged_to_the_replica(self, store: Any, server: _Server) -> None:
        store._primary._schema_ready = False
        server.primary_ddl_fails = True
        with pytest.raises(RuntimeError, match="primary: connection refused"):
            store.get_by_id("D-20261207-052")
        assert store._replicas[0].failure_count == 0, "a primary error counted against the replica's circuit breaker"


class TestEveryReaderOfAWriteDecisionReadsThePrimary:
    """Each caller of ``get_by_id_current`` fails when it reads the older replica copy instead."""

    def test_stored_digest(self, store: Any, server: _Server) -> None:
        store.write_block(_blk(60))
        assert store.get_by_id("D-20261207-060") is None, "positive control failed: the replica must be behind"
        with patch("mind_mem.storage.get_block_store", lambda ws: store):
            assert block_create.stored_digest("ws", "D-20261207-060") != ""

    def test_apply_create_precheck_refuses_before_any_write(self, store: Any, server: _Server) -> None:
        from mind_mem.apply_create import create_new_blocks

        store.write_block(_blk(61))
        before = server.writes
        refusal = create_new_blocks(store, [_blk(62), _blk(61, Statement="other")], "create_block")
        assert refusal and "D-20261207-061" in refusal
        assert server.writes == before and "D-20261207-062" not in server.primary, "a block was written before the taken id was seen"

    def test_taken_new_ids_sees_a_record_the_replica_has_not_got(self, store: Any, server: _Server) -> None:
        from mind_mem.apply_create import taken_new_ids

        store.write_block(_blk(63))
        proposal = {"Ops": [{"op": "append_block", "patch": "[D-20261207-063]\nStatement: x\nStatus: active\n"}]}
        assert taken_new_ids(store, proposal) == ["D-20261207-063"]

    def test_inbox_write_sees_the_same_drop_on_the_primary(self, store: Any, server: _Server, tmp_path: Path) -> None:
        from mind_mem.governance_gate import GovernanceGate
        from mind_mem.inbox_write import land_inbox_block

        drop = {"_id": "SIG-20261207-064", "Source": "inbox", "Statement": "x", "Subject": "s", "Status": "quarantined"}
        admissions: list[str] = []
        real_admit = GovernanceGate.admit_block

        def counting_admit(self: Any, **kw: Any) -> Any:
            admissions.append(str(kw.get("block_id")))
            return real_admit(self, **kw)

        with patch("mind_mem.storage.get_block_store", lambda ws: store), patch.object(GovernanceGate, "admit_block", counting_admit):
            first = land_inbox_block(str(tmp_path), "drop.md", drop, content="c")
            writes = server.writes
            again = land_inbox_block(str(tmp_path), "drop.md", drop, content="c")
        assert first == again == "SIG-20261207-064"
        assert server.writes == writes, "the same drop was written a second time"
        assert admissions == ["SIG-20261207-064"], "the same drop opened a second admission: its holder was read from the replica"

    def test_migrate_copy_names_an_identical_record_unchanged(self, store: Any, server: _Server) -> None:
        store.write_block(_blk(65))
        assert store.get_by_id("D-20261207-065") is None, "positive control failed: the replica must be behind"
        result = copy_blocks(store, [dict(_blk(65))])
        assert result.unchanged == ["D-20261207-065"] and not result.conflicts

    def test_supersede_validates_closed_slots_against_the_primary_list(self, store: Any, server: _Server, tmp_path: Path) -> None:
        from mind_mem import apply_engine

        store.write_block(_blk(66))
        seen: list[list[str]] = []

        def spy(ws: str, blocks: Any, *, active_blocks: Any, target: Any = None) -> None:
            seen.append([str(b["_id"]) for b in active_blocks])

        op = {"target": "D-20261207-066", "new_block": "[D-20261207-067]\nStatement: next\nStatus: active\n"}
        with patch("mind_mem.closed_slots._validate_slot_payload", spy):
            ok, message = apply_engine._op_supersede_decision("decisions/DECISIONS.md", op, store, str(tmp_path))
        assert ok, message
        assert seen == [["D-20261207-066"]]

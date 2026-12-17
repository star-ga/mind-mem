"""Read-after-write on a real Postgres primary and streaming replica, with the replica held behind.

Skipped unless both ``MIND_MEM_TEST_PG_DSN`` (the primary) and
``MIND_MEM_TEST_PG_REPLICA_DSN`` (a hot standby of it) are set. The replica's
replay is paused (``pg_wal_replay_pause``, which needs the right to call it on
the standby), so a read from it is older than a write that returned. Each case
runs in its own schema. The fake-based twin is ``test_replica_read_after_write.py``.

    MIND_MEM_TEST_PG_DSN="postgresql://USER@127.0.0.1:PRIMARY_PORT/DB" \\
    MIND_MEM_TEST_PG_REPLICA_DSN="postgresql://USER@127.0.0.1:REPLICA_PORT/DB" \\
        pytest tests/test_postgres_replica_read_after_write_live.py
"""

from __future__ import annotations

import contextlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from mind_mem import block_cas, block_create
from mind_mem.block_cas import StaleBlockError
from mind_mem.block_create import WriteVerificationError
from mind_mem.governance_gate import get_gate

pytestmark = pytest.mark.skipif(
    not (os.environ.get("MIND_MEM_TEST_PG_DSN") and os.environ.get("MIND_MEM_TEST_PG_REPLICA_DSN")),
    reason="MIND_MEM_TEST_PG_DSN and MIND_MEM_TEST_PG_REPLICA_DSN not both set - no primary with a streaming replica",
)

_SOURCE = "decisions/DECISIONS.md"


def _blk(n: int, **extra: Any) -> dict[str, Any]:
    return {"_id": f"D-20261207-{n:03d}", "_source_file": _SOURCE, "Statement": f"s{n}", "Status": "active", **extra}


class _Cluster:
    def __init__(self, psycopg: Any, primary_dsn: str, replica_dsn: str, store: Any, workspace: str) -> None:
        self.primary = psycopg.connect(primary_dsn, autocommit=True)
        self.replica = psycopg.connect(replica_dsn, autocommit=True)
        self.store, self.workspace = store, workspace

    def caught_up(self) -> None:
        for _ in range(200):
            if (
                self.primary.execute("select pg_current_wal_lsn()").fetchone()[0]
                == self.replica.execute("select pg_last_wal_replay_lsn()").fetchone()[0]
            ):
                return
            time.sleep(0.05)
        pytest.fail("the replica did not catch up with the primary")

    @contextlib.contextmanager
    def behind(self) -> Iterator[None]:
        """The replica replays nothing inside the block, so every write made in it is missing there."""
        self.caught_up()
        try:
            self.replica.execute("select pg_wal_replay_pause()")
        except Exception as exc:
            pytest.skip(f"cannot pause replay on the replica: {exc}")
        try:
            yield
        finally:
            self.replica.execute("select pg_wal_replay_resume()")
            self.caught_up()

    def on_replica(self, block_id: str) -> str | None:
        """The stored text of the row on the replica (read with plain SQL, past the store), or None when it has no such row."""
        row = self.replica.execute(f"SELECT content FROM {self.store._primary._schema}.blocks WHERE id = %s", (block_id,)).fetchone()
        return None if row is None else str(row[0])


@pytest.fixture
def cluster(tmp_path: Path) -> Iterator[_Cluster]:
    psycopg = pytest.importorskip("psycopg", reason="psycopg not installed")
    from mind_mem.storage import get_block_store

    primary_dsn, replica_dsn = os.environ["MIND_MEM_TEST_PG_DSN"], os.environ["MIND_MEM_TEST_PG_REPLICA_DSN"]
    schema = f"mm_r6_{uuid.uuid4().hex[:10]}"
    (tmp_path / "decisions").mkdir()
    (tmp_path / _SOURCE).write_text("# D\n", encoding="utf-8")
    (tmp_path / "mind-mem.json").write_text(
        json.dumps({"block_store": {"backend": "postgres", "dsn": primary_dsn, "replicas": [replica_dsn], "schema": schema}}),
        encoding="utf-8",
    )
    store = get_block_store(str(tmp_path))
    assert type(store).__name__ == "ReplicatedPostgresBlockStore", "positive control failed: the factory did not build the replicated store"
    store._primary._ensure_schema()
    live = _Cluster(psycopg, primary_dsn, replica_dsn, store, str(tmp_path))
    live.caught_up()
    try:
        yield live
    finally:
        with contextlib.suppress(Exception):
            live.replica.execute("select pg_wal_replay_resume()")
        with contextlib.suppress(Exception):
            live.primary.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        for conn in (live.primary, live.replica):
            conn.close()


@pytest.fixture
def proposal(cluster: _Cluster) -> Callable[[], Any]:
    return lambda: get_gate(cluster.workspace).admit_proposal(proposal_id="R6", content="[]", actor="pytest")


def _door_create_verified(c: _Cluster, n: int) -> None:
    block_create.create_verified(c.store, _blk(n))


def _door_land_batch(c: _Cluster, n: int) -> None:
    block_create.land_batch(c.store, [1], lambda p: [(1, _blk(n))], lambda ids: contextlib.nullcontext())


def _door_migrate_copy(c: _Cluster, n: int) -> None:
    from mind_mem.migrate_copy import copy_blocks

    result = copy_blocks(c.store, [_blk(n)])
    if result.errors:
        raise WriteVerificationError(str(result.errors))


def _door_apply_create(c: _Cluster, n: int) -> None:
    from mind_mem.apply_engine import execute_op

    patch = f"[D-20261207-{n:03d}]\nStatement: s{n}\nStatus: active\n"
    ok, message = execute_op(c.workspace, {"op": "append_block", "file": _SOURCE, "patch": patch}, store=c.store)
    if not ok:
        raise WriteVerificationError(message)


def _door_update_field(c: _Cluster, n: int) -> None:
    from mind_mem.apply_engine import execute_op

    c.store.write_block(_blk(n))
    ok, message = execute_op(
        c.workspace,
        {"op": "update_field", "file": _SOURCE, "target": f"D-20261207-{n:03d}", "field": "Statement", "value": "v2"},
        store=c.store,
    )
    if not ok:
        raise WriteVerificationError(message)


_PROPOSAL_DOORS = {
    "create_verified": _door_create_verified,
    "land_batch": _door_land_batch,
    "migrate_copy": _door_migrate_copy,
    "apply_create": _door_apply_create,
    "update_field_of_a_new_record": _door_update_field,
}


class TestAGoodWriteIsNotRefusedWhileTheReplicaIsBehind:
    @pytest.mark.parametrize("door", sorted(_PROPOSAL_DOORS))
    def test_door(self, cluster: _Cluster, proposal: Callable[[], Any], door: str) -> None:
        with proposal(), cluster.behind():
            _PROPOSAL_DOORS[door](cluster, 1)
            assert cluster.on_replica("D-20261207-001") is None, "positive control failed: the replica is not behind"

    def test_inbox_write(self, cluster: _Cluster) -> None:
        from mind_mem.inbox_write import land_inbox_block

        with cluster.behind():
            land_inbox_block(cluster.workspace, "drop.md", _blk(2, Status="quarantined"), content="c")
            assert cluster.on_replica("D-20261207-002") is None, "positive control failed: the replica is not behind"

    def test_delete_door(self, cluster: _Cluster, proposal: Callable[[], Any]) -> None:
        with cluster.behind():
            with proposal():
                cluster.store.write_block(_blk(3))
            seen = block_cas.door_read(cluster.store, "D-20261207-003")
            with get_gate(cluster.workspace).admit_delete("D-20261207-003", rationale="r6", actor="pytest"):
                out = block_cas.delete_unchanged(cluster.store, {"D-20261207-003": seen})
        assert out.removed == ("D-20261207-003",) and not out.refused

    def test_a_rewrite_is_read_back_as_the_primary_holds_it(self, cluster: _Cluster, proposal: Callable[[], Any]) -> None:
        with proposal():
            cluster.store.write_block(_blk(4))
        cluster.caught_up()
        with proposal(), cluster.behind():
            cluster.store.write_block(_blk(4, Statement="v2"))
            block, seen = block_cas.read_for_write(cluster.store, "D-20261207-004")
            assert block is not None and block["Statement"] == "v2"
            assert "s4" in str(cluster.on_replica("D-20261207-004")), "positive control failed: the replica is not behind"
            block_cas.ensure_unchanged(cluster.store, "D-20261207-004", seen)


class TestALostWriteIsStillRefused:
    @pytest.mark.parametrize("lag", [False, True])
    @pytest.mark.parametrize("plant", ["drop", "change"])
    def test_create_verified(self, cluster: _Cluster, proposal: Callable[[], Any], plant: str, lag: bool) -> None:
        primary = cluster.store._primary
        real = primary._insert_new

        def planted(block: dict[str, Any]) -> str:
            if plant == "drop":
                return str(block["_id"])
            return real({**block, "Statement": "tampered"})

        primary._insert_new = planted
        with proposal(), cluster.behind() if lag else contextlib.nullcontext():
            with pytest.raises(WriteVerificationError):
                block_create.create_verified(cluster.store, _blk(5))
        primary._insert_new = real
        with proposal():
            block_create.create_verified(cluster.store, _blk(6))  # the control: the same door with the plant removed is green

    def test_a_record_changed_by_another_writer_is_refused(self, cluster: _Cluster, proposal: Callable[[], Any]) -> None:
        with proposal():
            cluster.store.write_block(_blk(7))
            _, seen = block_cas.read_for_write(cluster.store, "D-20261207-007")
            cluster.store._primary.write_block(_blk(7, Statement="another writer"))
            with pytest.raises(StaleBlockError):
                block_cas.ensure_unchanged(cluster.store, "D-20261207-007", seen)


class TestAReaderWithNoWriteOfItsOwnMaySeeTheOlderCopy:
    def test_get_by_id_and_get_all(self, cluster: _Cluster, proposal: Callable[[], Any]) -> None:
        with proposal(), cluster.behind():
            cluster.store.write_block(_blk(8))
            assert cluster.store.get_by_id("D-20261207-008") is None, "documented: a replica read can be older than a write"
            assert "D-20261207-008" not in {b["_id"] for b in cluster.store.get_all()}
            assert cluster.store.get_by_id_primary("D-20261207-008") is not None
        assert cluster.store.get_by_id("D-20261207-008") is not None, "the replica serves the write once it has replayed it"


class TestUpdateAndDeleteReadTheirOwnWriteLive:
    @pytest.mark.parametrize("lag", [False, True])
    def test_a_correct_update_and_delete_are_not_refused(self, cluster: _Cluster, proposal: Callable[[], Any], lag: bool) -> None:
        with proposal():
            cluster.store.write_block(_blk(10))
        cluster.caught_up()
        with proposal(), cluster.behind() if lag else contextlib.nullcontext():
            block, seen = block_cas.read_for_write(cluster.store, "D-20261207-010")
            assert block is not None
            block_cas.write_unchanged(cluster.store, {**block, "Statement": "v2"}, seen)
            _, seen = block_cas.read_for_write(cluster.store, "D-20261207-010")
            with get_gate(cluster.workspace).admit_delete("D-20261207-010", rationale="r6", actor="pytest"):
                out = block_cas.delete_unchanged(cluster.store, {"D-20261207-010": seen})
        assert out.removed == ("D-20261207-010",) and not out.refused

    @pytest.mark.parametrize("lag", [False, True])
    @pytest.mark.parametrize("plant", ["drop", "change"])
    def test_a_dropped_or_changed_update_is_refused(self, cluster: _Cluster, proposal: Callable[[], Any], plant: str, lag: bool) -> None:
        with proposal():
            cluster.store.write_block(_blk(11))
        cluster.caught_up()
        primary = cluster.store._primary
        real = primary.write_block
        block, seen = block_cas.read_for_write(cluster.store, "D-20261207-011")
        assert block is not None
        new = {**block, "Statement": "v2"}

        def planted(blk: dict[str, Any], **kw: Any) -> str:
            return str(blk["_id"]) if plant == "drop" else real({**blk, "Statement": "tampered"}, **kw)

        primary.write_block = planted
        with proposal(), cluster.behind() if lag else contextlib.nullcontext():
            with pytest.raises(WriteVerificationError):
                block_cas.write_unchanged(cluster.store, new, seen)
        primary.write_block = real
        with proposal():
            block, seen = block_cas.read_for_write(cluster.store, "D-20261207-011")  # a tampered write did land: read again
            block_cas.write_unchanged(
                cluster.store, {**(block or {}), "Statement": "v2"}, seen
            )  # the control: the same door with the plant removed is green

    @pytest.mark.parametrize("lag", [False, True])
    def test_a_dropped_delete_is_refused(self, cluster: _Cluster, proposal: Callable[[], Any], lag: bool) -> None:
        with proposal():
            cluster.store.write_block(_blk(12))
        cluster.caught_up()
        primary = cluster.store._primary
        real = primary.delete_block
        seen = block_cas.door_read(cluster.store, "D-20261207-012")
        primary.delete_block = lambda block_id: True  # reports removed, leaves the row
        with get_gate(cluster.workspace).admit_delete("D-20261207-012", rationale="r6", actor="pytest"):
            with cluster.behind() if lag else contextlib.nullcontext():
                with pytest.raises(WriteVerificationError):
                    block_cas.delete_unchanged(cluster.store, {"D-20261207-012": seen})
            primary.delete_block = real
            assert block_cas.delete_unchanged(cluster.store, {"D-20261207-012": seen}).removed == ("D-20261207-012",)

    def test_closed_slot_validation_lists_the_just_landed_record(self, cluster: _Cluster, proposal: Callable[[], Any]) -> None:
        from mind_mem.read_own_write import get_all_current

        with proposal(), cluster.behind():
            cluster.store.write_block(_blk(13))
            assert "D-20261207-013" not in {b["_id"] for b in cluster.store.get_all(active_only=True)}, "positive control failed"
            assert "D-20261207-013" in {b["_id"] for b in get_all_current(cluster.store, active_only=True)}


def _as_another_door(call: Callable[[], Any]) -> None:
    """Run *call* the way another thread would: with no write-version sink of this door open."""
    import contextvars

    from mind_mem import write_version

    def run() -> None:
        write_version._SINK.set(None)
        block_cas._EXPECT.set(None)  # another door has no expectation of this door's
        call()

    contextvars.copy_context().run(run)


class TestAWriteAnotherDoorReplacedLaterIsNotALostWriteLive:
    @pytest.mark.parametrize("lag", [False, True])
    def test_an_update_replaced_by_a_later_write_is_not_refused(self, cluster: _Cluster, proposal: Callable[[], Any], lag: bool) -> None:
        with proposal():
            cluster.store.write_block(_blk(20))
        cluster.caught_up()
        primary = cluster.store._primary
        real = primary.write_block
        block, seen = block_cas.read_for_write(cluster.store, "D-20261207-020")
        assert block is not None

        def then_another_door(blk: dict[str, Any], **kw: Any) -> str:
            out = real(blk, **kw)
            _as_another_door(lambda: real({**blk, "Statement": "another door, later"}))
            return out

        primary.write_block = then_another_door
        with proposal(), cluster.behind() if lag else contextlib.nullcontext():
            block_cas.write_unchanged(cluster.store, {**block, "Statement": "v2"}, seen)
        primary.write_block = real
        assert cluster.store._primary.get_by_id("D-20261207-020")["Statement"] == "another door, later"

    def test_a_delete_followed_by_a_later_create_is_not_refused(self, cluster: _Cluster, proposal: Callable[[], Any]) -> None:
        with proposal():
            cluster.store.write_block(_blk(21))
        cluster.caught_up()
        primary = cluster.store._primary
        real_delete, real_write = primary.delete_block, primary.write_block
        seen = block_cas.door_read(cluster.store, "D-20261207-021")

        def then_made_again(block_id: str) -> bool:
            done = real_delete(block_id)

            def remake() -> None:
                with proposal():
                    real_write(_blk(21, Statement="made again"))

            _as_another_door(remake)
            return done

        primary.delete_block = then_made_again
        with get_gate(cluster.workspace).admit_delete("D-20261207-021", rationale="r6", actor="pytest"):
            out = block_cas.delete_unchanged(cluster.store, {"D-20261207-021": seen})
        primary.delete_block = real_delete
        assert out.removed == ("D-20261207-021",) and primary.get_by_id("D-20261207-021")["Statement"] == "made again"

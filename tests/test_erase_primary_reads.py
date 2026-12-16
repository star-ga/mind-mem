# Copyright 2026 STARGA, Inc.
"""The erase plan and its late pass read the corpus as the primary holds it, never a lagging replica.

A store that serves reads from a replica (``ReplicatedPostgresBlockStore``) can answer
``get_all()`` with a copy older than the last write. The erase closure is a write
decision: a derived block the replica has not received yet must still be tombstoned.
The stand-in store below answers ``get_all`` from a replica that holds no derived
block and ``get_all_primary`` with the derived block.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

S, D1 = "D-20260101-501", "IMP-D6-D1"
_DERIVED = {"_id": D1, "Status": "active", "DerivedFrom": S}


class _LaggingReplicaStore:
    """A replicated row store whose replica has not yet received the derived block."""

    def __init__(self) -> None:
        self.reads: list[str] = []

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        self.reads.append("replica")
        return []

    def get_all_primary(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        self.reads.append("primary")
        return [dict(_DERIVED)]


@pytest.fixture
def lagging(monkeypatch: pytest.MonkeyPatch) -> _LaggingReplicaStore:
    from mind_mem import storage

    store = _LaggingReplicaStore()
    monkeypatch.setattr(storage, "_backend_name", lambda *_args, **_kw: "postgres")
    monkeypatch.setattr(storage, "get_block_store", lambda *_args, **_kw: store)
    return store


def test_the_plan_reads_the_primary_and_reaches_a_block_the_replica_lacks(lagging: _LaggingReplicaStore, tmp_path: Path) -> None:
    from mind_mem.derivation_closure import RELATION_FIELD, plan_delete

    plan = plan_delete(str(tmp_path), {S})
    assert dict(plan.reached) == {D1: RELATION_FIELD}, "the plan read a lagging replica and missed the derived block"
    assert lagging.reads == ["primary"], lagging.reads


def test_the_late_pass_reads_the_primary_too(lagging: _LaggingReplicaStore, tmp_path: Path) -> None:
    from mind_mem.derivation_closure import ERASE, RELATION_FIELD, ErasePlan, late_derivations

    late = late_derivations(str(tmp_path), ErasePlan(frozenset({S}), ERASE))
    assert dict(late.reached) == {D1: RELATION_FIELD}, "the late pass read a lagging replica and missed the derived block"
    assert lagging.reads == ["primary"], lagging.reads


def test_a_store_with_one_copy_is_read_as_before(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from mind_mem import storage
    from mind_mem.derivation_closure import RELATION_FIELD, plan_delete

    class _SingleStore:
        def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
            return [dict(_DERIVED)]

    monkeypatch.setattr(storage, "_backend_name", lambda *_args, **_kw: "postgres")
    monkeypatch.setattr(storage, "get_block_store", lambda *_args, **_kw: _SingleStore())
    assert dict(plan_delete(str(tmp_path), {S}).reached) == {D1: RELATION_FIELD}

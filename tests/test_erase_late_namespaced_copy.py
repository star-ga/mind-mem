# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" fixture is the argument of each test)
"""The late pass of an erase tombstones a new namespaced copy of a block the plan already reached.

An id can have one copy per corpus. The plan freezes the copies it saw; a writer
that creates another copy of a reached id while the delete scope is open (an
import into ``shared/memory/IMPORTED.md`` of a root summary) used to be dropped by
the late pass, which skipped every id the plan had reached. The late pass now
tombstones every copy of a reached id that is not yet a tombstone, in every corpus.
"""

from __future__ import annotations

from pathlib import Path

from test_derivation_closure import _chain
from test_erase_namespaced_corpora import corpus, status_in  # noqa: F401
from test_erase_reaches_derived_blocks import D1, S
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

SHARED_COPY = "shared/memory/IMPORTED.md"


def _erase_while(root: Path, during: str, block: str) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.storage import get_block_store

    with get_gate(str(root)).admit_delete(S, rationale="erase the source block"):
        _w(root, during, block)  # another writer, inside the open delete scope
        assert get_block_store(str(root)).delete_block(S)


def test_a_new_namespaced_copy_of_a_reached_id_is_tombstoned(corpus: Path) -> None:
    from mind_mem.derivation_closure import plan_delete

    assert D1 in plan_delete(str(corpus), {S}).reached, "positive control: the plan reaches the root copy"
    assert not (corpus / SHARED_COPY).exists(), "positive control: no shared copy before the scope"
    _erase_while(corpus, SHARED_COPY, _blk(D1, "zqLATECOPYcanary"))
    assert status_in(corpus, "memory/IMPORTED.md", D1) == "tombstoned"
    assert status_in(corpus, SHARED_COPY, D1) == "tombstoned", "the late pass skipped a new copy of a reached id"
    late = [row["metadata"] for row in _chain(str(corpus)) if row["metadata"].get("door") == "derivation_closure.tombstone"][-1]
    assert late["closure_namespaces"].get(D1) == ["", "shared"], late


def test_the_late_pass_does_not_rewrite_a_copy_the_plan_already_tombstoned(corpus: Path) -> None:
    from mind_mem.derivation_closure import ERASE, ErasePlan, late_derivations, plan_delete, tombstone_closure
    from mind_mem.governance_gate import get_gate

    plan = plan_delete(str(corpus), {S})
    tombstone_closure(get_gate(str(corpus)), plan, "test", "")
    assert dict(late_derivations(str(corpus), plan).reached) == {}, "a reached id with every copy tombstoned came back"
    assert late_derivations(str(corpus), ErasePlan(frozenset({S}), "retire")).reached == {}
    assert ERASE == plan.delete_class

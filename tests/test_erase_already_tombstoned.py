# Copyright 2026 STARGA, Inc.
"""A derived block that is already a tombstone stays in the plan, and the late pass leaves it alone.

* The plan reaches a derived id whose every copy is a tombstone: the id stays in
  ``reached``, so the authorisation row names it (``closure_ids``,
  ``closure_relations``) and the ceiling counts it. Only ids of the frozen plan
  given to the late pass are dropped, and only while each copy is a tombstone.
* The late pass reads a tombstone in any spelling (``Tombstoned``) as done, so it
  writes no second tombstone batch for it. Positive control: the same copy set
  back to ``active`` comes back.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mind_mem.block_store import _render_block
from mind_mem.init_workspace import init

SOURCE, DERIVED = "D-20260101-501", "IMP-D6SP-D1"
SPELLINGS = ("tombstoned", "Tombstoned", "TOMBSTONED")


def seed_one_derivation(tmp_path: Path) -> tuple[str, Path]:
    """A workspace with SOURCE and DERIVED (``DerivedFrom: SOURCE``); returns it and DERIVED's file."""
    ws = str(tmp_path / "w")
    os.makedirs(ws)
    init(ws)
    source = {"_id": SOURCE, "Statement": "s", "Status": "active"}
    Path(ws, "decisions", "DECISIONS.md").write_text(_render_block(source), encoding="utf-8")
    path = Path(ws, "memory", "IMPORTED.md")
    path.write_text(_render_block({"_id": DERIVED, "Statement": "d", "Status": "active", "DerivedFrom": SOURCE}), encoding="utf-8")
    return ws, path


def _respell(path: Path, status: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert "Status: tombstoned" in text, "positive control: the erase wrote the tombstone"
    path.write_text(text.replace("Status: tombstoned", f"Status: {status}"), encoding="utf-8")


def _tombstoned(tmp_path: Path, status: str) -> tuple[str, Path, object]:
    from mind_mem.derivation_closure import plan_delete, tombstone_closure
    from mind_mem.governance_gate import get_gate

    ws, path = seed_one_derivation(tmp_path)
    plan = plan_delete(ws, {SOURCE})
    tombstone_closure(get_gate(ws), plan, "test", "")
    _respell(path, status)
    return ws, path, plan


@pytest.mark.parametrize("status", SPELLINGS)
def test_an_already_tombstoned_derived_id_stays_in_the_plan(tmp_path: Path, status: str) -> None:
    from mind_mem.derivation_closure import RELATION_FIELD, plan_delete

    ws, _path, _plan = _tombstoned(tmp_path, status)
    plan = plan_delete(ws, {SOURCE})
    assert dict(plan.reached) == {DERIVED: RELATION_FIELD}, f"a derived id spelled {status!r} left the plan"
    stamp = plan.stamp(None)
    assert stamp["closure_ids"] == [DERIVED] and stamp["closure_relations"] == {DERIVED: RELATION_FIELD}, stamp


def test_the_ceiling_counts_an_already_tombstoned_derived_id(tmp_path: Path) -> None:
    from mind_mem.derivation_closure import CEILING_KEY, CONFIG_SECTION, ClosureRefused, plan_delete

    ws, _path, _plan = _tombstoned(tmp_path, "tombstoned")
    config_path = Path(ws, "mind-mem.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_path.write_text(json.dumps({**config, CONFIG_SECTION: {CEILING_KEY: 0}}), encoding="utf-8")
    with pytest.raises(ClosureRefused, match="1 derived blocks exceed"):
        plan_delete(ws, {SOURCE})


@pytest.mark.parametrize("status", SPELLINGS)
def test_the_late_pass_reads_every_spelling_of_a_tombstone_as_done(tmp_path: Path, status: str) -> None:
    from mind_mem.derivation_closure import late_derivations

    ws, path, plan = _tombstoned(tmp_path, status)
    assert dict(late_derivations(ws, plan).reached) == {}, f"a tombstone spelled {status!r} came back in the late pass"
    path.write_text(path.read_text(encoding="utf-8").replace(f"Status: {status}", "Status: active"), encoding="utf-8")
    assert set(late_derivations(ws, plan).reached) == {DERIVED}, "positive control: a live copy of a planned id comes back"

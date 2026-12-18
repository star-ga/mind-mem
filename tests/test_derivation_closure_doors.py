# Copyright 2026 STARGA, Inc.
"""The plan of a delete scope, its ceiling refusal text, the open derivation and the repeated-key source form.

Each case names its exact answer, so an id kept as a number, a repeat kept, a refusal reworded or a source
form skipped fails on a named case.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mind_mem.derivation_closure import ClosureRefused, current_derivation, deriving_from, plan_delete, source_ids_of

S, D1, D2 = "D-20260101-901", "D-20260101-902", "D-20260101-903"


def _blk(block_id: str, extra: str = "") -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-01\nStatement: s {block_id}{extra}\nStatus: active\n\n"


def _workspace(tmp_path: Path, ceiling: int | None) -> str:
    from mind_mem.init_workspace import init

    root = str(tmp_path / "ws")
    init(root)
    if ceiling is not None:
        cfg_path = os.path.join(root, "mind-mem.json")
        cfg = json.loads(open(cfg_path, encoding="utf-8").read())
        cfg["derivation_closure"] = {"max_closure": ceiling}
        open(cfg_path, "w", encoding="utf-8").write(json.dumps(cfg))
    with open(os.path.join(root, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(_blk(S) + _blk(D1, f"\nDerivedFrom: {S}") + _blk(D2, f"\nDerivedFrom: {D1}"))
    return root


def test_the_open_derivation_names_each_source_once_as_text_in_first_seen_order() -> None:
    with deriving_from([7, "B-2", 7, "a"]) as sources:
        assert sources == ("7", "B-2", "a")
        assert current_derivation() == ("7", "B-2", "a")
    assert current_derivation() == ()


def test_a_plan_names_its_sources_as_text(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, None)
    plan = plan_delete(ws, [901, S])
    assert plan.sources == frozenset({"901", S})
    assert dict(plan.reached) == {D1: "field:DerivedFrom", D2: "field:DerivedFrom"}


def test_a_closure_over_the_ceiling_is_refused_with_its_counts_and_the_setting(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, 1)
    with pytest.raises(ClosureRefused) as caught:
        plan_delete(ws, [S])
    assert str(caught.value) == (
        "refusing the erase of 1 block(s): 2 derived blocks exceed the configured ceiling of 1 "
        "(derivation_closure.max_closure); nothing was removed"
    )


def test_an_empty_workspace_name_plans_the_current_directory_under_its_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path, 1)
    monkeypatch.chdir(ws)
    with pytest.raises(ClosureRefused, match="2 derived blocks exceed the configured ceiling of 1"):
        plan_delete("", [S])


@pytest.mark.parametrize("field", [[], ()], ids=["list", "tuple"])
def test_an_empty_list_field_still_reads_the_repeated_key_lines(field: object) -> None:
    block = {"DerivedFrom": field, "_unparsed": [f"DerivedFrom: {D1}", "Other: x", f"DerivedFrom: {D2}, {S}"]}
    assert source_ids_of(block) == (D1, D2, S)

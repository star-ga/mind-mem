# Copyright 2026 STARGA, Inc.
"""The shape of an erase plan: frozen, compared and shown by its closure, stamped in id order, ceiling 1000 by default."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

from mind_mem.derivation_closure import ERASE, ErasePlan, closure_ceiling

S, D1, D2 = "D-20260101-001", "D-20260101-002", "D-20260101-003"


def _copy(namespace: str) -> SimpleNamespace:
    return SimpleNamespace(corpus=SimpleNamespace(namespace=namespace), path=None, status="active")


def _plan(copies: dict) -> ErasePlan:
    return ErasePlan(frozenset({S}), ERASE, reached={D2: "field", D1: "edge"}, copies=copies)  # not in id order


def test_a_plan_is_frozen() -> None:
    plan = _plan({})
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.reached = {}  # type: ignore[misc]


def test_two_plans_of_one_closure_are_equal_whatever_copies_they_hold() -> None:
    assert _plan({D1: (_copy(""),)}) == _plan({D1: (_copy("shared"),), D2: (_copy(""),)})
    assert _plan({}) != ErasePlan(frozenset({S}), ERASE, reached={D1: "edge"}), "positive control: the closure is compared"


def test_the_shown_plan_holds_no_copy() -> None:
    assert "zqCOPYMARK" not in repr(_plan({D1: (_copy("zqCOPYMARK"),)}))


def test_the_stamp_names_the_closure_in_id_order() -> None:
    stamped = _plan({D2: (_copy("shared"), _copy("")), D1: (_copy(""),)}).stamp(None)
    assert list(stamped["closure_relations"]) == [D1, D2]  # type: ignore[call-overload]
    assert list(stamped["closure_namespaces"]) == [D1, D2]  # type: ignore[call-overload]
    assert stamped["closure_namespaces"] == {D1: [""], D2: ["", "shared"]}
    assert stamped["closure_ids"] == [D1, D2]


def test_the_default_ceiling_is_one_thousand(tmp_path: Path) -> None:
    assert closure_ceiling(str(tmp_path)) == 1000
